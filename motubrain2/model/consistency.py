"""Noise levels and stochastic consistency transitions for the consistency sampler."""

import math

import torch


def shift_level(level, shift):
    return shift * level / (1 + (shift - 1) * level)


def noise_grid(steps: int, shift: float) -> tuple[float, ...]:
    if steps < 1 or not math.isfinite(shift) or shift <= 0:
        raise ValueError("steps and shift must be positive and finite")
    base = torch.linspace(1, 0, steps + 1, device="cpu", dtype=torch.float32)
    levels = [shift_level(t, shift) for t in base.tolist()]
    return tuple(torch.tensor(levels, dtype=torch.bfloat16).float().tolist())


def cm_step(state, velocity, level, next_level, *, generator=None, noise=None):
    """Estimate clean data, then draw the input to the next denoiser call."""
    clean = state - level * velocity
    if next_level == 0:
        return clean
    if noise is None:
        noise = torch.randn(
            state.shape, generator=generator, device=state.device, dtype=state.dtype
        )
    return (1 - next_level) * clean + next_level * noise
