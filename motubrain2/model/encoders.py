"""Encode RGB camera clips and text instructions with public pretrained models."""

from contextlib import contextmanager
from pathlib import Path
from threading import RLock

import torch


_text_precision_lock = RLock()


@contextmanager
def _text_precision(device):
    if device.type != "cuda":
        with torch.autocast(device.type, enabled=False):
            yield
        return
    # TF32 is process-wide. Serialize concurrent text encoders and restore the
    # caller's setting even if an encoder forward raises.
    with _text_precision_lock:
        previous = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            with torch.autocast("cuda", dtype=torch.float32):
                yield
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous


class T5GemmaTextEncoder:
    def __init__(self, tokenizer, model, *, device, max_length=4096):
        if type(max_length) is not int or max_length < 1:
            raise ValueError("max_length must be a positive integer")
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.model = model.eval().requires_grad_(False).to(self.device)
        self.max_length = max_length

    @classmethod
    def from_pretrained(cls, source, *, device, dtype=torch.bfloat16, max_length=4096):
        from transformers import AutoTokenizer, T5GemmaConfig, T5GemmaEncoderModel

        tokenizer = AutoTokenizer.from_pretrained(source)
        config = T5GemmaConfig.from_pretrained(source)
        # Only materialize the encoder side of the encoder-decoder checkpoint.
        config.is_encoder_decoder = False
        model, info = T5GemmaEncoderModel.from_pretrained(
            source,
            config=config,
            torch_dtype=dtype,
            attn_implementation="eager",
            output_loading_info=True,
        )
        if info["missing_keys"] or info["mismatched_keys"]:
            raise ValueError(
                "checkpoint is missing weights required by the T5Gemma encoder"
            )
        return cls(tokenizer, model, device=device, max_length=max_length)

    @torch.inference_mode()
    def encode(self, prompt):
        """Return the final encoder states of the instruction tokens."""
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=self.max_length
        )
        ids = inputs["input_ids"].to(self.device)
        mask = inputs["attention_mask"].to(self.device)
        # Keep BF16 weights in storage and evaluate CUDA text features in IEEE FP32.
        with _text_precision(self.device):
            features = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
        text = features[0, mask[0].bool()].detach().cpu().contiguous()
        return {"text": text, "text_valid": torch.ones(len(text), dtype=torch.bool)}


def _video_tokens(latent, patch_size):
    channels, frames, height, width = latent.shape
    if height % patch_size or width % patch_size:
        raise ValueError("Wan latent height and width must be divisible by patch_size")
    rows, cols = height // patch_size, width // patch_size
    grid = latent.reshape(channels, frames, rows, patch_size, cols, patch_size)
    # Raster order within a view; channels vary fastest inside a spatial patch.
    return grid.permute(1, 2, 4, 3, 5, 0).reshape(frames, rows, cols, -1)


def _wan22_stage_key(name):
    """Translate the nested resampler of the original 48-channel Wan VAE."""
    side, _, index, path = name.split(".", 3)
    direction = "down" if side == "encoder" else "up"
    base = f"{side}.{direction}_blocks.{index}."
    parts = path.split(".")
    if parts[0] != direction + "samples":
        return base + path
    _, layer, op, *suffix = parts
    if op in {"resample", "time_conv"}:
        return base + ".".join([direction + "sampler", op, *suffix])
    if op == "shortcut":
        return base + ".".join(["resnets", layer, "conv_shortcut", *suffix])
    if op == "residual":
        unit, param = suffix
        attrs = {"0": "norm1", "2": "conv1", "3": "norm2", "6": "conv2"}
        return base + ".".join(["resnets", layer, attrs[unit], param])
    raise ValueError(f"unexpected Wan2.2 resampler parameter {name!r}")


def load_wan_vae(source, *, dtype=torch.bfloat16, subfolder=None, config_source=None):
    """Load a Diffusers VAE or an original .pth plus the official 2.2 VAE config."""
    from diffusers import AutoencoderKLWan

    if Path(source).suffix != ".pth":
        if config_source is not None:
            raise ValueError(
                "config_source applies only to original Wan2.2 .pth weights"
            )
        return AutoencoderKLWan.from_pretrained(
            source, subfolder=subfolder, torch_dtype=dtype or torch.float32
        )
    from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers

    config = AutoencoderKLWan.load_config(
        config_source or "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        subfolder=subfolder if config_source else "vae",
    )
    if config.get("z_dim") != 48 or not config.get("is_residual"):
        raise ValueError(
            "an original Wan2.2 .pth needs its 48-channel residual VAE config"
        )
    state = torch.load(source, weights_only=True, mmap=True, map_location="cpu")
    # The Diffusers single-file mapper covers the shared Wan VAE layers.
    # Wan2.2 down/up stages nest residual layers and resamplers under a stage.
    common, stages = {}, {}
    for key, tensor in state.items():
        if key.startswith(("encoder.downsamples.", "decoder.upsamples.")):
            dest = _wan22_stage_key(key)
            if dest in stages:
                raise ValueError(f"duplicate Wan2.2 tensor {dest!r}")
            stages[dest] = tensor
        else:
            common[key] = tensor
    converted = convert_wan_vae_to_diffusers(common)
    if len(stages) + len(converted) != len(state) or stages.keys() & converted.keys():
        raise ValueError("invalid or incomplete Wan2.2 VAE parameter mapping")
    with torch.device("meta"):
        vae = AutoencoderKLWan.from_config(config)
    vae.load_state_dict({**converted, **stages}, strict=True, assign=True)
    return vae if dtype is None else vae.to(dtype=dtype)


class WanVideoEncoder:
    """Turn synchronized, independently resized TCHW uint8 cameras into WAM tokens."""

    def __init__(self, vae, *, device, dtype=torch.bfloat16, offload=False):
        self.device = torch.device(device)
        self.dtype = dtype
        # Round the division to IEEE FP32 before scaling. A CUDA reciprocal
        # multiply can round the central uint8 intensities differently.
        levels = (torch.arange(256, dtype=torch.float64) / 255).float()
        self.rgb_levels = levels.mul_(2).sub_(1).to(self.device, dtype)
        config = vae.config
        self.spatial_stride = config.scale_factor_spatial
        self.temporal_stride = config.scale_factor_temporal
        stats = dict(device=self.device, dtype=self.dtype)
        self.mean = torch.as_tensor(config.latents_mean, **stats).reshape(-1, 1, 1, 1)
        std = torch.as_tensor(config.latents_std, **stats).reshape(-1, 1, 1, 1)
        self.inv_std = std.float().reciprocal()
        # The original 48-channel checkpoint stores FP32 parameters. CUDA
        # autocast selects BF16 convolutions while retaining precise norm scales.
        self.vae = vae.eval().requires_grad_(False).to("cpu" if offload else self.device)
        if offload:
            from motubrain2.model.offload import with_cpu_weights

            self.encode_views = with_cpu_weights(
                self.encode_views, self.device, self.vae.encoder, self.vae.quant_conv
            )
        elif self.device.type != "cuda":
            self.vae.to(dtype=dtype)

    @classmethod
    def from_pretrained(
        cls, source, *, device, dtype=torch.bfloat16, subfolder=None, config_source=None, offload=False
    ):
        vae = load_wan_vae(
            source,
            dtype=None if torch.device(device).type == "cuda" else dtype,
            subfolder=subfolder,
            config_source=config_source,
        )
        return cls(vae, device=device, dtype=dtype, offload=offload)

    def _encode_clip(self, frames):
        pixels = self.rgb_levels[frames.to(device=self.device, dtype=torch.long)]
        pixels = pixels.permute(1, 0, 2, 3).unsqueeze(0).contiguous()
        with torch.autocast(
            self.device.type, dtype=self.dtype, enabled=self.device.type == "cuda"
        ):
            posterior = self.vae.encode(pixels).latent_dist
            normalized = (posterior.mode()[0] - self.mean) * self.inv_std
        return normalized.float().cpu()

    @torch.inference_mode()
    def encode_views(
        self,
        clips,
        *,
        latent_frames,
        observed_frames=1,
        view_ids=None,
        patch_size=1,
        rope_mode="per_view",
        history_clips=None,
    ):
        """Encode observed camera frames and leave future slots empty.

        Both frame counts use latent time units. A clip of k latent frames
        requires 1 + (k - 1) * temporal_stride equally spaced RGB frames.
        """
        if type(latent_frames) is not int or type(observed_frames) is not int:
            raise ValueError("latent_frames and observed_frames must be integers")
        if latent_frames < 1 or not 1 <= observed_frames <= latent_frames:
            raise ValueError(
                "expected 1 <= observed_frames <= latent_frames"
            )
        if type(patch_size) is not int or patch_size < 1:
            raise ValueError("patch_size must be a positive integer")
        if rope_mode not in ("per_view", "hw_offset"):
            raise ValueError("rope_mode must be per_view or hw_offset")
        ids = list(range(len(clips))) if view_ids is None else list(view_ids)
        if not clips or len(ids) != len(clips) or len(set(ids)) != len(ids):
            raise ValueError("each camera needs a distinct view ID")
        if any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("view IDs must be nonnegative integers")

        length = 1 + (observed_frames - 1) * self.temporal_stride
        if len(clips[0]) != length:
            raise ValueError(f"expected {length} observed RGB frames per view")
        result = {k: [] for k in ("video", "video_positions", "observed", "view_ids")}
        if history_clips is None:
            history_clips = [None] * len(clips)
        elif len(history_clips) != len(clips) or self.temporal_stride != 4:
            raise ValueError(
                "sparse history requires a matching Wan clip for each camera"
            )
        row_offset = col_offset = 0
        for clip, view_id, past in zip(clips, ids, history_clips, strict=True):
            if (
                clip.dtype != torch.uint8
                or clip.ndim != 4
                or tuple(clip.shape[:2]) != (length, 3)
            ):
                raise ValueError(
                    "camera clips must be synchronized uint8 [T,3,H,W] RGB tensors"
                )
            pixels_per_patch = self.spatial_stride * patch_size
            if any(
                size < pixels_per_patch or size % pixels_per_patch
                for size in clip.shape[-2:]
            ):
                raise ValueError(
                    f"camera height and width must be positive multiples of {pixels_per_patch}"
                )
            grid = _video_tokens(self._encode_clip(clip), patch_size)
            frames, rows, cols, width = grid.shape
            if frames != 1 + (length - 1) // self.temporal_stride:
                raise ValueError(
                    "unexpected temporal compression for the configured Wan VAE"
                )
            memory_frames = 0
            if past is not None:
                if (
                    past.dtype != torch.uint8
                    or past.shape[1:] != clip.shape[1:]
                    or len(past) not in (5, 9)
                ):
                    raise ValueError(
                        "sparse history needs five or nine RGB frames matching the current camera"
                    )
                # Separate VAE calls establish independent causal contexts for memory and current.
                memory = _video_tokens(self._encode_clip(past), patch_size)
                memory_frames = 1 + (len(past) - 1) // self.temporal_stride
                if memory.shape != (memory_frames, rows, cols, width):
                    raise ValueError("unexpected compressed Wan history shape")
            tokens = grid.new_zeros(memory_frames + latent_frames, rows, cols, width)
            if memory_frames:
                tokens[:memory_frames] = memory
            tokens[memory_frames : memory_frames + frames] = grid
            positions = torch.cartesian_prod(
                torch.arange(len(tokens)),
                torch.arange(rows) + row_offset,
                torch.arange(cols) + col_offset,
            )
            result["video"].append(tokens.flatten(0, 2))
            result["video_positions"].append(positions)
            result["observed"].append(positions[:, 0] < memory_frames + observed_frames)
            result["view_ids"].append(
                torch.full((len(positions),), view_id, dtype=torch.long)
            )
            if rope_mode == "hw_offset":
                row_offset += rows
                col_offset += cols
        return {name: torch.cat(parts) for name, parts in result.items()}
