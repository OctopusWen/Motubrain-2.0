"""Joint video/action sampling. Time one denotes noise, zero denotes clean data."""

from contextlib import nullcontext
import json
import math
from pathlib import Path

import torch

from motubrain2.model.consistency import cm_step, noise_grid
from motubrain2.inference.dit_cache import DiTCache
from motubrain2.inference.streams import InferenceStreams


def sampling_shifts(sampler, video_shift, action_shift):
    if sampler not in ("euler", "consistency"):
        raise ValueError("sampler must be euler or consistency")
    if video_shift is None:
        video_shift = 6.0 if sampler == "consistency" else 1.0
    if action_shift is None:
        action_shift = 1.0
    for shift in (video_shift, action_shift):
        if type(shift) not in (int, float) or not math.isfinite(shift) or shift <= 0:
            raise ValueError("grid shifts must be positive and finite")
    return video_shift, action_shift


def sampling_options(
    directory, sampler=None, steps=None, video_shift=None, action_shift=None
):
    directory = Path(directory)
    if directory.is_file() and directory.suffix == ".safetensors":
        from motubrain2.checkpoints.convert import _snapshot_files

        _, config_path = _snapshot_files(directory, None)
        directory = config_path.parent
    path = directory / "sampling.json"
    saved = json.loads(path.read_text()) if path.exists() else {}
    if not isinstance(saved, dict):
        raise ValueError("sampling metadata must be a JSON object")
    names = {"cm": "consistency", "euler": "euler"}
    if saved.get("solver", "euler") not in names:
        raise ValueError("unknown sampling solver in model bundle")
    default = names[saved.get("solver", "euler")]
    sampler = default if sampler is None else sampler
    settings = saved if sampler == default else {}
    if steps is None:
        steps = settings.get("steps", 4 if sampler == "consistency" else 16)
    if type(steps) is not int or steps < 1:
        raise ValueError("sampling steps must be a positive integer")
    video_shift, action_shift = sampling_shifts(
        sampler,
        settings.get("video_shift") if video_shift is None else video_shift,
        settings.get("action_shift") if action_shift is None else action_shift,
    )
    return dict(
        sampler=sampler, steps=steps, video_shift=video_shift, action_shift=action_shift
    )


def constrain(video, action, batch, action_prefix=None):
    video = torch.where(batch["observed"][:, :, None], batch["video"], video)
    if action_prefix is not None:
        action = torch.cat((action_prefix, action[:, action_prefix.size(1) :]), dim=1)
    return video, action.masked_fill(~batch["action_valid"], 0)


def _video_frames(batch):
    """Group contiguous camera frames before evaluating frame-level time embeddings."""
    observed = batch["observed"]
    positions = batch["video_positions"]
    if observed.ndim != 2 or positions.shape != (*observed.shape, 3):
        raise ValueError("video positions must match [batch, tokens, 3]")
    if observed.dtype != torch.bool or not observed.shape[1]:
        raise ValueError("frame conditioning requires a nonempty boolean observation mask")
    views = batch.get("view_ids", torch.zeros_like(observed, dtype=torch.long))
    if views.shape != observed.shape:
        raise ValueError("view IDs must match the observation mask")
    starts = torch.ones_like(observed)
    starts[:, 1:] = (views[:, 1:] != views[:, :-1]) | (
        positions[:, 1:, 0] != positions[:, :-1, 0]
    )
    frame_ids = starts.long().cumsum(1) - 1
    counts = starts.sum(1)
    if not (counts == counts[0]).all():
        raise ValueError("batched examples must have the same frame count")
    frame_observed = observed[starts].reshape(observed.shape[0], int(counts[0]))
    if not torch.equal(frame_observed.gather(1, frame_ids), observed):
        raise ValueError("observation masks must be constant within each frame")
    return {**batch, "video_frame_ids": frame_ids}, frame_observed


def _raw_cm_noise(video, action, query, generator):
    # Controller coordinates vary more slowly than action time in the released sampler.
    action_noise = torch.randn(
        action.transpose(1, 2).shape,
        device=action.device,
        dtype=action.dtype,
        generator=generator,
    ).transpose(1, 2)
    full = isinstance(query, slice) and query == slice(None)
    tokens = video.size(1) if full else query.numel()
    video_noise = torch.randn(
        (video.size(0), tokens, video.size(2)),
        device=video.device,
        dtype=video.dtype,
        generator=generator,
    )
    if not full:
        video_noise = torch.zeros_like(video).index_copy_(1, query, video_noise)
    return video_noise, action_noise


@torch.no_grad()
def sample(
    model,
    batch,
    video_noise,
    action_noise,
    *,
    steps,
    sampler="euler",
    video_shift=None,
    action_shift=None,
    generator=None,
    raw_video_query=None,
    multistream="off",
    execution=None,
    action_prefix=None,
    dit_cache=None,
):
    """Sample once, optionally locking previously planned actions during real-time chunking.

    Raw CM uses all video tokens (slice(None)) or packed query indices.
    An action prefix has shape [batch, prefix_steps, action_dim].
    """
    if steps < 1:
        raise ValueError("steps must be positive")
    if action_prefix is not None:
        if (
            action_prefix.ndim != 3
            or action_prefix.size(0) != action_noise.size(0)
            or action_prefix.size(2) != action_noise.size(2)
            or action_prefix.size(1) > action_noise.size(1)
        ):
            raise ValueError("action prefix must fit [batch, actions, action_dim]")
        action_prefix = action_prefix.to(action_noise) if action_prefix.size(1) else None
        if action_prefix is not None and not torch.isfinite(action_prefix).all():
            raise ValueError("action prefix must be finite")
    video_shift, action_shift = sampling_shifts(sampler, video_shift, action_shift)
    frame_observed = None
    if getattr(getattr(model, "config", None), "zero_condition_time", False) is True:
        batch, frame_observed = _video_frames(batch)
    uniform_euler = frame_observed is None and sampler == "euler" and video_shift == action_shift == 1
    if uniform_euler:
        # Prior native bundles use FP32 uniform times and divide velocity by steps.
        video_grid = action_grid = [1 - i / steps for i in range(steps + 1)]
    else:
        video_grid = noise_grid(steps, video_shift)
        action_grid = noise_grid(steps, action_shift)
        if sampler == "euler":
            # The released schedules form the interval in BF16 before the FP32 update.
            video_deltas = (
                torch.tensor(video_grid, dtype=torch.bfloat16).diff().float().tolist()
            )
            action_deltas = (
                torch.tensor(action_grid, dtype=torch.bfloat16).diff().float().tolist()
            )
    if multistream != "off":
        if execution is not None:
            raise ValueError("choose a prepared execution or the multistream shortcut")
        execution = InferenceStreams(model, video_noise.device, multistream)
    options = {} if execution is None else {"execution": execution}
    request = (
        nullcontext()
        if execution is None
        else execution.request(model, video_noise.device)
    )
    cache = DiTCache(dit_cache) if dit_cache is not None and dit_cache.threshold is not None else None
    with request:
        video, action = constrain(video_noise, action_noise, batch, action_prefix)
        for i in range(steps):
            tv = video.new_full((video.shape[0],), video_grid[i])
            if action_prefix is not None:
                ta = action.new_full(action.shape[:2], action_grid[i])
                ta[:, : action_prefix.size(1)] = 0
            else:
                ta = (
                    tv
                    if video_grid is action_grid
                    else action.new_full((action.shape[0],), action_grid[i])
                )
            if frame_observed is not None:
                tv = tv[:, None].expand_as(frame_observed).masked_fill(frame_observed, 0)
            if cache is None:
                dv, da = model(video, action, tv, ta, batch, **options)
            else:
                dv, da = cache.step(
                    i, action.new_full((), action_grid[i]),
                    lambda: model(video, action, tv, ta, batch, **options),
                )
            if uniform_euler:
                video, action = video - dv / steps, action - da / steps
            elif sampler == "euler":
                video = video + dv.to(video.dtype) * video_deltas[i]
                action = action + da.to(action.dtype) * action_deltas[i]
            else:
                nv = na = None
                if raw_video_query is not None:
                    # Draw at every transition, including the final transition to zero.
                    nv, na = _raw_cm_noise(video, action, raw_video_query, generator)
                    dv, da = dv.to(video.dtype), da.to(action.dtype)
                video = cm_step(
                    video,
                    dv,
                    video_grid[i],
                    video_grid[i + 1],
                    generator=generator,
                    noise=nv,
                )
                action = cm_step(
                    action,
                    da,
                    action_grid[i],
                    action_grid[i + 1],
                    generator=generator,
                    noise=na,
                )
            video, action = constrain(video, action, batch, action_prefix)
        if cache is not None:
            cache.log_stats()
        return video, action
