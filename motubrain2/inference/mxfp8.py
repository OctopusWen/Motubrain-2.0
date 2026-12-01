"""MXFP8 video Linear modules backed by FlashInfer's public CUTLASS kernel.

Only inference is supported. The source checkpoint stays unchanged; an optional
overlay holds quantized weights in CUTLASS's scale-factor layout.
"""

import torch
from torch import nn


VIDEO_LINEARS = ("qkv", "projection", "up", "down")
BLOCK = 32


def _swizzle(scales):
    """Pack logical [rows, K/32] E8M0 scales into Blackwell 32x4x4 tiles."""
    rows, cols = scales.shape
    padded_rows = (rows + 127) // 128 * 128
    padded_cols = (cols + 3) // 4 * 4
    # A padded row/column is never read by GEMM; scale 1 is a benign value.
    padded = torch.full(
        (padded_rows, padded_cols), 127, device=scales.device, dtype=torch.uint8
    )
    padded[:rows, :cols] = scales.view(torch.uint8)
    tiles = padded.view(padded_rows // 128, 128, padded_cols // 4, 4)
    return (
        tiles.permute(0, 2, 1, 3)
        .reshape(-1, 4, 32, 4)
        .transpose(1, 2)
        .contiguous()
        .view(torch.float8_e8m0fnu)
        .flatten()
    )


def quantize(x):
    """Dynamic E4M3/UE8M0 quantization, with one scale per 32 K elements."""
    if x.ndim != 2 or x.shape[1] % BLOCK:
        raise ValueError("MXFP8 expects a matrix with K divisible by 32")
    blocks = x.float().reshape(x.shape[0], -1, BLOCK)
    amax = blocks.abs().amax(dim=-1)
    # E4M3's largest finite magnitude is 448. E8M0 represents powers of two.
    exponent = torch.ceil(torch.log2(torch.clamp(amax / 448.0, min=2.0**-127)))
    exponent = exponent.clamp(-127, 127)
    exponent = torch.where(amax == 0, torch.zeros_like(exponent), exponent)
    scale = torch.exp2(exponent)
    values = (blocks / scale[..., None]).clamp(-448, 448)
    q = values.reshape_as(x).to(torch.float8_e4m3fn).contiguous()
    scale_bytes = (exponent + 127).to(torch.uint8)
    return q, _swizzle(scale_bytes)


def _gemm():
    try:
        from flashinfer.gemm import mm_mxfp8
    except ImportError as error:
        raise ImportError(
            "MXFP8 inference requires flashinfer-python with its CUTLASS backend"
        ) from error
    return mm_mxfp8


class MXFP8Linear(nn.Module):
    """Inference-only Linear with prequantized weight and dynamic activation."""

    def __init__(self, source, *, packed=None):
        super().__init__()
        if source.training or source.weight.device.type != "cuda":
            raise ValueError("MXFP8 conversion requires an eval-mode CUDA Linear")
        if source.weight.dtype != torch.bfloat16:
            raise ValueError("MXFP8 conversion requires BF16 source weights")
        if torch.cuda.get_device_capability(source.weight.device)[0] < 10:
            raise ValueError("MXFP8 CUTLASS inference requires a Blackwell GPU")
        if source.weight.ndim != 2 or any(n % 128 for n in source.weight.shape):
            raise ValueError("MXFP8 video weights require N and K divisible by 128")
        if not torch.isfinite(source.weight).all():
            raise ValueError("MXFP8 source weight contains NaN or Inf")
        self.in_features = source.in_features
        self.out_features = source.out_features
        qweight, scale = quantize(source.weight.detach()) if packed is None else packed
        expected_scale = (
            ((self.out_features + 127) // 128) * 128
            * ((self.in_features // BLOCK + 3) // 4) * 4
        )
        if (
            qweight.shape != source.weight.shape
            or qweight.dtype != torch.float8_e4m3fn
            or scale.numel() != expected_scale
            or scale.dtype != torch.float8_e8m0fnu
        ):
            raise ValueError("invalid CUTLASS MXFP8 weight or scale buffer")
        self.register_buffer("qweight", qweight)
        self.register_buffer("scale", scale)
        self.register_buffer(
            "bias", None if source.bias is None else source.bias.detach().clone()
        )
        self.eval()

    @classmethod
    def from_canonical(cls, in_features, out_features, *, bias=False, device="meta"):
        """Build a load target without materializing a BF16 weight."""
        if in_features % 128 or out_features % 128:
            raise ValueError("MXFP8 weight dimensions must be multiples of 128")
        self = cls.__new__(cls)
        nn.Module.__init__(self)
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("qweight", torch.empty(
            out_features, in_features, dtype=torch.float8_e4m3fn, device=device
        ))
        self.register_buffer("scale", torch.empty(
            out_features, in_features // BLOCK, dtype=torch.uint8, device=device
        ))
        self.register_buffer("bias", torch.empty(
            out_features, dtype=torch.bfloat16, device=device
        ) if bias else None)
        self.register_buffer("_packed_scale", None, persistent=False)
        self.eval()
        return self

    def pack_canonical_scale(self):
        if self.scale.dtype != torch.uint8 or self.scale.shape != (
            self.out_features, self.in_features // BLOCK
        ):
            raise ValueError("invalid canonical MXFP8 scale")
        self._packed_scale = _swizzle(self.scale)

    def forward(self, value):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("MXFP8Linear is inference-only")
        if value.shape[-1] != self.in_features:
            raise ValueError("MXFP8 input width does not match weight")
        shape = value.shape[:-1]
        matrix = value.reshape(-1, self.in_features).contiguous()
        if not matrix.shape[0]:
            return value.new_empty((*shape, self.out_features))
        qa, sa = quantize(matrix)
        out = _gemm()(
            qa,
            self.qweight.T,
            sa.view(torch.uint8),
            (self._packed_scale if hasattr(self, "_packed_scale") else self.scale).view(torch.uint8),
            out_dtype=torch.bfloat16,
            backend="cutlass",
        )
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*shape, self.out_features)


def quantize_video_layers(model, packed=None):
    """Replace the four video GEMMs in each WAM block after device placement."""
    for index, block in enumerate(model.blocks):
        video = block.streams[0]
        for name in VIDEO_LINEARS:
            layer = getattr(video, name)
            if not isinstance(layer, nn.Linear):
                raise TypeError(f"blocks.{index}.streams.0.{name} is not Linear")
            if layer.bias is not None:
                raise ValueError(f"blocks.{index}.streams.0.{name} must be bias-free")
            if layer.training or layer.weight.device.type != "cuda":
                raise ValueError(f"blocks.{index}.streams.0.{name} needs eval CUDA weights")
            if layer.weight.dtype != torch.bfloat16 or any(
                size % 128 for size in layer.weight.shape
            ):
                raise ValueError(f"blocks.{index}.streams.0.{name} needs BF16 weights with N and K divisible by 128")
    for index, block in enumerate(model.blocks):
        video = block.streams[0]
        for name in VIDEO_LINEARS:
            key = f"blocks.{index}.streams.0.{name}"
            tensors = None if packed is None else packed[key]
            setattr(video, name, MXFP8Linear(getattr(video, name), packed=tensors))
    return model
