"""Precision-sensitive operations used by the world/action transformer."""

from functools import lru_cache
from importlib.util import find_spec

import torch
from torch import nn
from torch.nn import functional as F


@lru_cache(maxsize=1)
def _apex_rmsnorm():
    if find_spec("fused_layer_norm_cuda") is None:
        return None
    try:
        from apex.normalization.fused_layer_norm import fused_rms_norm_affine
    except ImportError:
        return None
    return fused_rms_norm_affine


class AffineRMSNorm(nn.RMSNorm):
    def forward(self, x, *, packed=False):
        if not packed:
            return super().forward(x)
        if x.is_cuda and x.numel() and not torch.compiler.is_compiling():
            fused = _apex_rmsnorm()
            if fused is not None:
                return fused(x, self.weight, self.normalized_shape, self.eps)
        if (
            not torch.is_grad_enabled()
            and torch.version.cuda is not None
            and x.dtype == torch.bfloat16
            and self.weight.dtype == x.dtype
            and use_triton_rms(x)
        ):
            from motubrain2.model._rms import affine_rms_inference

            return affine_rms_inference(x, self.weight, self.eps)
        return F.rms_norm(
            x.float(), self.normalized_shape, self.weight.float(), self.eps
        ).to(x.dtype)


@lru_cache(maxsize=1)
def has_triton():
    return find_spec("triton") is not None


def use_triton_rms(x):
    return (
        x.is_cuda
        and x.numel() > 0
        and x.dtype in (torch.float16, torch.bfloat16)
        and x.size(-1) <= 16384
        and has_triton()
    )


def scaled_rms(x, scale, offset, *, packed):
    # Packed RTC tokens add the offset in FP32 before rounding to the compute dtype.
    if packed and use_triton_rms(x):
        from motubrain2.model._rms import scaled_rms_forward

        return scaled_rms_forward(x, scale, offset)
    factor = scale.float() + offset if packed else (scale + offset).float()
    normalized = F.rms_norm(x.float(), (x.shape[-1],), eps=1e-6)
    return (normalized * factor).to(x.dtype)


def swiglu(left, right):
    a = left.float()
    return (a * torch.sigmoid(a) * right.float()).to(left.dtype)


fused_swiglu = torch.compile(swiglu, fullgraph=True, dynamic=True)


@lru_cache(maxsize=1)
def _flash_attention_4():
    try:
        from flash_attn.cute import flash_attn_varlen_func
    except ImportError:
        return None
    return flash_attn_varlen_func


def attention(q, k, v, valid, *, packed):
    """Attend to valid keys, using FlashAttention-4 when available on Blackwell."""
    if (
        packed
        and q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and torch.cuda.get_device_capability(q.device) in ((10, 0), (10, 3))
        and q.size(-1) in (64, 128)
        and not torch.compiler.is_compiling()
    ):
        flash = _flash_attention_4()
        if flash is not None:
            batch, heads, nq, head_dim = q.shape
            nk = k.size(2)
            q, k, v = (x.transpose(1, 2).contiguous() for x in (q, k, v))
            cuq = torch.arange(batch + 1, dtype=torch.int32, device=q.device) * nq
            if valid is None:
                cuk = torch.arange(batch + 1, dtype=torch.int32, device=q.device) * nk
                k, v = k.flatten(0, 1), v.flatten(0, 1)
            else:
                lengths = valid.sum(1, dtype=torch.int32)
                cuk = F.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))
                k, v = k[valid], v[valid]
            output = flash(
                q.flatten(0, 1),
                k,
                v,
                cu_seqlens_q=cuq,
                cu_seqlens_k=cuk,
                max_seqlen_q=nq,
                max_seqlen_k=nk,
            )[0]
            return output.reshape(batch, nq, heads, head_dim).transpose(1, 2)
    mask = None if valid is None else valid[:, None, None, :]
    return F.scaled_dot_product_attention(q, k, v, mask)
