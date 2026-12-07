"""Four-step consistency sampling for distilled Entangle human-video-conditioned policies."""

from contextlib import nullcontext
import json
from pathlib import Path

import torch

from motubrain2.entangle.horizon import (
    AdaptiveHorizon,
    AdaptiveHorizonConfig,
    AdaptiveHorizonResult,
)
from motubrain2.inference.sampling import (
    _raw_cm_noise,
    _video_frames,
    constrain,
    sampling_options,
    sampling_shifts,
)
from motubrain2.inference.streams import InferenceStreams
from motubrain2.model.consistency import cm_step, noise_grid


def entangle_sampling_options(
    directory,
    steps=None,
    video_shift=None,
    action_shift=None,
):
    """Resolve step count and time shifts for a distilled Entangle bundle.

    Defaults to the released four-step Consistency Model recipe:
    ``sampler="consistency"``, ``steps=4``, ``video_shift=5.0``, ``action_shift=1.0``.
    """
    path = Path(directory)
    if path.is_file() and path.suffix == ".safetensors":
        from motubrain2.checkpoints.convert import _snapshot_files

        _, cfg_path = _snapshot_files(path, None)
        path = cfg_path.parent
    sampling_file = path / "sampling.json"
    if sampling_file.exists():
        saved = json.loads(sampling_file.read_text())
        if not isinstance(saved, dict):
            raise ValueError("sampling metadata must be a JSON object")
        resolved = sampling_options(
            directory,
            sampler="consistency",
            steps=steps,
            video_shift=video_shift,
            action_shift=action_shift,
        )
        return resolved

    chosen_steps = 4 if steps is None else steps
    if type(chosen_steps) is not int or chosen_steps < 1:
        raise ValueError("sampling steps must be a positive integer")
    v_shift, a_shift = sampling_shifts(
        "consistency",
        5.0 if video_shift is None else video_shift,
        1.0 if action_shift is None else action_shift,
    )
    return dict(
        sampler="consistency",
        steps=chosen_steps,
        video_shift=v_shift,
        action_shift=a_shift,
    )


@torch.no_grad()
def sample_entangle(
    model,
    batch,
    video_noise,
    action_noise,
    *,
    steps=4,
    sampler="consistency",
    video_shift=5.0,
    action_shift=1.0,
    ref_latent_frames=0,
    ref_spatial_tokens=0,
    generator=None,
    multistream="off",
    execution=None,
    action_prefix=None,
    adaptive_horizon: AdaptiveHorizonConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor, AdaptiveHorizonResult | None]:
    """Run four-step consistency denoising with pinned reference + observation frames.

    Returns ``(video, action, horizon_result)`` where ``horizon_result`` is
    populated when ``adaptive_horizon`` is enabled and reference tokens exist.
    """
    if sampler not in ("consistency", "cm"):
        raise ValueError(f"Entangle-Distill uses consistency sampling, got {sampler!r}")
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

    video_shift, action_shift = sampling_shifts("consistency", video_shift, action_shift)

    frame_observed = None
    if getattr(getattr(model, "config", None), "zero_condition_time", False) is True:
        batch, frame_observed = _video_frames(batch)

    video_grid = noise_grid(steps, video_shift)
    action_grid = noise_grid(steps, action_shift)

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

    ah_tracker = None
    ah_step = None
    if (
        adaptive_horizon is not None
        and adaptive_horizon.enabled
        and ref_latent_frames > 0
        and ref_spatial_tokens > 0
    ):
        ah_tracker = AdaptiveHorizon(
            ref_latent_frames=ref_latent_frames,
            ref_spatial_tokens=ref_spatial_tokens,
            config=adaptive_horizon,
        )
        ah_step = (
            min(adaptive_horizon.attention_step, steps - 1)
            if adaptive_horizon.attention_step is not None
            else min(steps // 2, steps - 1)
        )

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
            tv_cond = (
                tv[:, None].expand_as(frame_observed).masked_fill(frame_observed, 0)
                if frame_observed is not None
                else tv
            )
            step_options = dict(options)
            if ah_tracker is not None and i == ah_step:
                step_options["attention_observer"] = ah_tracker.observe

            dv, da = model(video, action, tv_cond, ta, batch, **step_options)
            nv, na = _raw_cm_noise(video, action, slice(None), generator)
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

    horizon_result = ah_tracker.finalize() if ah_tracker is not None else None
    return video, action, horizon_result
