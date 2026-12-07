"""A dense multistream diffusion transformer implemented with PyTorch SDPA."""

import math
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import repeat

import torch
from torch import nn
from torch.nn import functional as F

from motubrain2.model.config import ModelConfig
from motubrain2.model.operators import (
    AffineRMSNorm,
    attention,
    fused_swiglu,
    has_triton,
    scaled_rms,
    swiglu,
    use_triton_rms,
)


def rotary_angles(positions, widths, base):
    angles = []
    for axis, width in enumerate(widths):
        if width:
            indices = torch.arange(
                width // 2, device=positions.device, dtype=torch.float32
            )
            freq = torch.exp((-2 * indices / width) * math.log(base))
            phase = positions[..., axis, None].float() * freq
            angles.append((phase.cos()[:, None], phase.sin()[:, None]))
    return angles


def rotate(x, angles):
    offset = 0
    parts = []
    for cos, sin in angles:
        size = cos.shape[-1]
        left, right = x[..., offset : offset + 2 * size].float().chunk(2, dim=-1)
        parts.extend((left * cos - right * sin, right * cos + left * sin))
        offset += 2 * size
    return torch.cat([*parts, x[..., offset:]], dim=-1) if parts else x


def rotary_table(angles, width):
    # Each frequency rotates one pair of coordinates inside its own axis.
    cs, ss, partner = [], [], []
    offset = 0
    for c, s in angles:
        c, s = c.squeeze(1), s.squeeze(1)
        n = c.size(-1)
        index = torch.arange(n, device=c.device, dtype=torch.int32) + offset
        cs.extend((c, c))
        ss.extend((-s, s))
        partner.extend((index + n, index))
        offset += 2 * n
    if offset < width:
        tail = (*cs[0].shape[:-1], width - offset)
        cs.append(cs[0].new_ones(tail))
        ss.append(ss[0].new_zeros(tail))
        partner.append(
            torch.arange(offset, width, device=cs[0].device, dtype=torch.int32)
        )
    return torch.cat(cs, -1), torch.cat(ss, -1), torch.cat(partner)


def _restore_valid(packed, valid):
    result = packed.new_zeros((*valid.shape, *packed.shape[1:]))
    result[valid] = packed
    return result


def _on_valid(op, x, valid, **kwargs):
    """Project packed tokens so padding cannot change the GEMM shape."""
    if valid is None:
        return op(x, **kwargs)
    return _restore_valid(op(x[valid], **kwargs), valid)


def _modulated_rms(x, scale, offset, *, packed):
    if packed and torch.is_grad_enabled():
        # The packed Triton kernel is forward-only. Keep its FP32 scale addition.
        return scaled_rms(x, scale.float(), offset, packed=False)
    return scaled_rms(x, scale, offset, packed=packed)


class InputEmbedding(nn.Sequential):
    def forward(self, x, *, packed=False):
        return self[1](self[0](x), packed=packed)


@dataclass(frozen=True)
class _FrameEmbedding:
    """Keep video conditioning frame-wise until after its learned projections."""

    values: torch.Tensor
    indices: torch.Tensor

    def expand(self, values):
        return values[self.indices]


class Stream(nn.Module):
    def __init__(self, cfg, *, output=True):
        super().__init__()
        self.heads = cfg.heads
        self.ffn_activation = cfg.ffn_activation
        head_dim = cfg.width // cfg.heads
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(cfg.width, 4 * cfg.width))
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width, bias=False)
        self.query_norm = AffineRMSNorm(head_dim, eps=1e-6)
        self.key_norm = AffineRMSNorm(head_dim, eps=1e-6)
        if output:
            self.projection = nn.Linear(cfg.width, cfg.width, bias=False)
            self.up = nn.Linear(cfg.width, 2 * cfg.ffn_dim, bias=False)
            self.down = nn.Linear(cfg.ffn_dim, cfg.width, bias=False)

    def project(self, x, scales, angles, valid, packed):
        x = _modulated_rms(x, scales, 1, packed=packed)
        q, k, v = (
            _on_valid(self.qkv, x, valid).unflatten(-1, (self.heads, 3, -1)).unbind(-2)
        )
        q = self.normalize_qk(q, self.query_norm, angles, valid, packed)
        k = self.normalize_qk(k, self.key_norm, angles, valid, packed)
        return q, k, v.transpose(1, 2)

    def normalize_qk(self, x, norm, angles, valid, packed):
        if isinstance(angles, tuple):
            from motubrain2.model._rms import scaled_rms_forward

            return scaled_rms_forward(x, norm.weight, 0, *angles).transpose(1, 2)
        if packed and not angles:
            return _on_valid(norm, x, valid, packed=True).transpose(1, 2)
        normalized = F.rms_norm(
            x.float(), norm.normalized_shape, norm.weight.float(), norm.eps
        )
        return rotate(normalized.transpose(1, 2), angles).to(x.dtype)

    def prepare(self, x, time, angles, valid, packed):
        if isinstance(time, _FrameEmbedding):
            modulation = time.expand(self.modulation(time.values))
        else:
            modulation = self.modulation(time)
            if time.ndim == 2:
                modulation = modulation.unsqueeze(1)
        modulation = modulation.chunk(4, -1)
        return self.project(x, modulation[0], angles, valid, packed), modulation[1:]

    def project_attention(self, attention, valid=None):
        return _on_valid(self.projection, attention.transpose(1, 2).flatten(2), valid)

    def update(self, x, projected, modulation, valid=None, packed=False):
        gate, scale, ffn_gate = modulation
        x = x + _modulated_rms(projected, gate.tanh(), 0, packed=packed)
        left, right = _on_valid(
            self.up, _modulated_rms(x, scale, 1, packed=packed), valid
        ).chunk(2, dim=-1)
        if self.ffn_activation == "reglu":
            # Match the checkpoint's positive zero on inactive ReGLU gates.
            activation = torch.where(left > 0, left.float() * right.float(), 0.0).to(left.dtype)
        else:
            activation = (
                fused_swiglu(left, right)
                if left.is_cuda and has_triton()
                else swiglu(left, right)
            )
        return x + _modulated_rms(
            _on_valid(self.down, activation, valid),
            ffn_gate.tanh(),
            0,
            packed=packed,
        )


class FeatureKV(nn.Module):
    """Keys and values from a frozen encoder, visible to action queries."""

    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.input = nn.Linear(cfg.feature_dim, cfg.width, bias=False)
        self.kv = nn.Linear(cfg.width, 2 * cfg.width, bias=False)
        self.key_norm = AffineRMSNorm(cfg.width // cfg.heads, eps=1e-6)

    def forward(self, features, valid=None, *, packed=False):
        x = features.to(
            torch.bfloat16 if hasattr(self.input, "qweight") else self.input.weight.dtype
        )
        if valid is not None:
            x = x[valid]
        pairs = self.kv(self.input(x)).unflatten(-1, (self.heads, 2, -1))
        key, value = pairs.unbind(-2)
        key = self.key_norm(key, packed=packed)
        if valid is not None:
            key, value = _restore_valid(key, valid), _restore_valid(value, valid)
        return key.transpose(1, 2), value.transpose(1, 2)


def _serial_stage(name, fn, jobs):
    return [fn(*job) for job in jobs]


class Block(nn.Module):
    def __init__(self, cfg, index):
        super().__init__()
        self.index = index
        self.last = index == cfg.depth - 1
        self.streams = nn.ModuleList(
            [Stream(cfg), Stream(cfg), Stream(cfg, output=not self.last)]
        )
        end = cfg.depth if cfg.bridge_end is None else cfg.bridge_end
        self.bridge = cfg.bridge_start <= index < end
        self.directional = cfg.directional
        self.features = FeatureKV(cfg) if index in cfg.feature_layers else None
        self.feature_index = cfg.feature_layers.index(index) if self.features else None

    def forward(
        self,
        tokens,
        times,
        angles,
        condition,
        execution=None,
        *,
        packed=False,
        attention_observer=None,
    ):
        text_valid = condition["text_mask"]
        schedule = _serial_stage if execution is None else execution.stage
        token_masks = (None, None, text_valid if packed else None)
        prepared = schedule(
            "prepare",
            Stream.prepare,
            zip(self.streams, tokens, times, angles, token_masks, repeat(packed)),
        )
        projected, modulation = zip(*prepared)
        # Vision and language share an attention domain. Restrict the K/V
        # sequence itself to avoid allocating a quadratic topology mask.
        (vq, vk, vv), (aq, ak, av), (tq, tk, tv) = projected
        visual_queries = torch.cat((vq, tq), dim=2)
        visual_keys = torch.cat((vk, tk), dim=2)
        visual_values = torch.cat((vv, tv), dim=2)
        visual_mask = (
            None
            if text_valid is None
            else F.pad(text_valid, (vk.size(2), 0), value=True)
        )
        action_keys, action_values, action_mask = ak, av, None
        if self.bridge:
            action_keys = torch.cat((vk, ak, tk), dim=2)
            action_values = torch.cat((vv, av, tv), dim=2)
            if text_valid is not None:
                action_mask = F.pad(
                    text_valid, (vk.size(2) + ak.size(2), 0), value=True
                )
            if not self.directional:
                visual_keys, visual_values, visual_mask = (
                    action_keys,
                    action_values,
                    action_mask,
                )
        if self.features is not None:
            feature_mask = condition["feature_mask"]
            fk, fv = self.features(
                condition["features"][:, self.feature_index],
                feature_mask if packed else None,
                packed=packed,
            )
            if action_mask is not None:
                if feature_mask is None:
                    action_mask = F.pad(action_mask, (0, fk.size(2)), value=True)
                else:
                    action_mask = torch.cat((action_mask, feature_mask), dim=1)
            elif feature_mask is not None:
                action_mask = F.pad(feature_mask, (action_keys.size(2), 0), value=True)
            action_keys = torch.cat((action_keys, fk), dim=2)
            action_values = torch.cat((action_values, fv), dim=2)
        if self.bridge and attention_observer is not None:
            attention_observer(self.index, aq, action_keys, action_mask)
        action_out = attention(
            aq, action_keys, action_values, action_mask, packed=packed
        )
        attended = attention(
            visual_queries,
            visual_keys,
            visual_values,
            visual_mask,
            packed=packed,
        )
        video_out, text_out = attended.split((vq.size(2), tq.size(2)), dim=2)
        attended = (video_out, action_out, text_out)
        # The final layer only emits predictions for vision and action.
        attended = attended[:2] if self.last else attended
        projected = schedule(
            "output", Stream.project_attention, zip(self.streams, attended, token_masks)
        )
        outputs = schedule(
            "ffn",
            Stream.update,
            zip(
                self.streams, tokens, projected, modulation, token_masks, repeat(packed)
            ),
        )
        if self.last:
            outputs.append(tokens[2])
        return outputs


class OutputHead(nn.Module):
    def __init__(self, width, out_dim):
        super().__init__()
        self.scale = nn.Sequential(nn.SiLU(), nn.Linear(width, width))
        self.output = nn.Linear(width, out_dim)

    def forward(self, x, time, *, packed=False):
        if isinstance(time, _FrameEmbedding):
            scale = time.expand(self.scale(time.values))
        else:
            scale = self.scale(time)
            if time.ndim == 2:
                scale = scale.unsqueeze(1)
        return self.output(_modulated_rms(x, scale, 1, packed=packed))


class WorldActionModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        width = config.width
        self.video_input = InputEmbedding(
            nn.Linear(config.video_dim, width), AffineRMSNorm(width, eps=1e-6)
        )
        action_features = config.action_dim * (2 if config.mask_embedding else 1)
        self.action_input = InputEmbedding(
            nn.Linear(action_features, width), AffineRMSNorm(width, eps=1e-6)
        )
        self.text_input = nn.Linear(config.text_dim, width)
        self.views = (
            nn.Embedding(config.view_count, width) if config.view_count else None
        )
        if config.null_text_length:
            self.register_buffer(
                "null_text", torch.zeros(config.null_text_length, config.text_dim)
            )
        self.time_mlp = nn.Sequential(
            nn.Linear(config.time_dim, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.blocks = nn.ModuleList(Block(config, i) for i in range(config.depth))
        self.video_output = OutputHead(width, config.video_dim)
        self.action_output = OutputHead(width, config.action_dim)

    def time_embedding(self, t):
        half = self.config.time_dim // 2
        freq = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device).float() / half
        )
        weight_dtype = self.time_mlp[0].weight.dtype
        time_dtype = (
            torch.bfloat16 if self.config.zero_condition_time else weight_dtype
        )
        phase = (t.to(time_dtype) * 1000).float()[..., None] * freq
        features = torch.cat((phase.cos(), phase.sin()), dim=-1)
        return self.time_mlp(features.to(time_dtype).to(weight_dtype))

    def _frame_timesteps(self, video, action, video_time, action_time, condition):
        batch, tokens = video.shape[:2]
        if (
            video_time.ndim != 2
            or video_time.shape[0] != batch
            or not video_time.shape[1]
        ):
            raise ValueError("video_time must have shape [batch, latent_frames]")
        frame_ids = condition.get("video_frame_ids")
        frames = video_time.shape[1]
        if (
            frame_ids is None
            or frame_ids.shape != (batch, tokens)
            or frame_ids.dtype != torch.long
            or frame_ids.device != video.device
        ):
            raise ValueError(
                "video_frame_ids must be int64 [batch, video_tokens] "
                "on the video device"
            )
        if (frame_ids < 0).any() or (frame_ids >= frames).any():
            raise ValueError("video_frame_ids must index the supplied latent frames")
        if action_time.shape == (batch,):
            action_time = action_time[:, None].expand(action.shape[:2])
        elif action_time.shape != action.shape[:2]:
            raise ValueError("action_time must be sample-wise or [batch, actions]")
        # Preserve the three separate GEMM batches: samples, actual frames, actions.
        # In particular, neither time MLP nor video AdaLN runs once per video token.
        tc = self.time_embedding(video_time.new_zeros(batch))
        tv = self.time_embedding(video_time.flatten())
        ta = self.time_embedding(action_time.reshape(-1)).reshape(
            batch, action.shape[1], -1
        )
        frame_indices = frame_ids + (
            torch.arange(batch, device=frame_ids.device)[:, None] * frames
        )
        return _FrameEmbedding(tv, frame_indices), ta, tc

    def forward(
        self,
        video,
        action,
        video_time,
        action_time,
        condition,
        *,
        execution=None,
        attention_observer=None,
    ):
        """Predict velocity with sample-wise or frame-wise video timesteps."""
        precision = nullcontext()
        if video.is_cuda and self.video_input[0].weight.dtype == torch.bfloat16:
            # BF16 projections and FP32 normalization and residuals.
            precision = torch.autocast("cuda", dtype=torch.bfloat16)
        with precision:
            return self._velocity(
                video,
                action,
                video_time,
                action_time,
                condition,
                execution,
                attention_observer=attention_observer,
            )

    def _velocity(
        self,
        video,
        action,
        video_time,
        action_time,
        condition,
        execution,
        *,
        attention_observer=None,
    ):
        if execution is not None and (self.training or torch.is_grad_enabled()):
            raise ValueError(
                "staged execution requires eval mode and disabled gradients"
            )
        cfg = self.config
        dtype = self.video_input[0].weight.dtype
        video, action = video.to(dtype), action.to(dtype)
        action_valid = condition["action_valid"]
        action = action.masked_fill(~action_valid, 0)
        if cfg.mask_embedding:
            action = torch.cat((action, action_valid.to(action.dtype)), dim=-1)
        text = condition["text"]
        if not text.shape[1] and cfg.null_text_length:
            text = self.null_text.expand(video.shape[0], -1, -1)
            condition = {
                **condition,
                "text_valid": torch.ones_like(text[..., 0], dtype=torch.bool),
            }
        # Check padding once per model call rather than synchronizing each block.
        text_valid = condition["text_valid"]
        feature_valid = condition.get("features_valid")
        condition = {
            **condition,
            "text_mask": None if text_valid.all() else text_valid,
            "feature_mask": None
            if feature_valid is None or feature_valid.all()
            else feature_valid,
        }
        # Per-token RTC timesteps use packed kernels for the action prefix.
        packed = action_time.ndim == 2 or cfg.zero_condition_time
        visual = self.video_input(video, packed=packed)
        if self.views is not None:
            visual = visual + self.views(condition["view_ids"])
        tokens = [
            visual,
            self.action_input(action, packed=packed),
            _on_valid(
                self.text_input,
                text.to(dtype),
                condition["text_mask"] if packed else None,
            ),
        ]
        if cfg.zero_condition_time:
            tv, ta, tc = self._frame_timesteps(
                video, action, video_time, action_time, condition
            )
        elif action_time.ndim == 2:
            if action_time.shape != action.shape[:2]:
                raise ValueError("per-token action time must match [batch, actions]")
            tv = self.time_embedding(video_time)
            ta = self.time_embedding(action_time)
            tc = tv
        else:
            tv, ta = self.time_embedding(
                torch.stack((video_time, action_time), dim=1)
            ).unbind(1)
            tc = tv
        video_angles = rotary_angles(
            condition["video_positions"], cfg.video_rope, cfg.rope_base
        )
        positions = torch.arange(action.shape[1], device=action.device)[None, :, None]
        action_positions = positions * cfg.action_frequency_scale
        action_time_offset = condition.get("action_time_offset")
        if action_time_offset is not None:
            offset = torch.as_tensor(
                action_time_offset, device=action.device, dtype=torch.float32
            )
            if offset.ndim == 0:
                offset = offset.expand(action.shape[0])
            if offset.shape != (action.shape[0],):
                raise ValueError("action_time_offset must be scalar or [batch]")
            action_positions = action_positions.float() + offset[:, None, None]
        action_angles = rotary_angles(
            action_positions, [cfg.action_rope], cfg.rope_base
        )
        if packed and not torch.is_grad_enabled() and use_triton_rms(visual):
            head_dim = cfg.width // cfg.heads
            if video_angles:
                video_angles = rotary_table(video_angles, head_dim)
            if action_angles:
                action_angles = rotary_table(action_angles, head_dim)
        for block in self.blocks:
            tokens = block(
                tokens,
                (tv, ta, tc),
                (video_angles, action_angles, []),
                condition,
                execution,
                packed=packed,
                attention_observer=attention_observer,
            )
        video = self.video_output(tokens[0], tv, packed=packed)
        action = self.action_output(tokens[1], ta, packed=packed)
        return video.float(), action.float()
