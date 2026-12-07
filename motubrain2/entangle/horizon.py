"""Adaptive Horizon (AH) execution truncation and reference-video clock synchronization."""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class AdaptiveHorizonConfig:
    """Deterministic V->A reference-attention truncation parameters."""

    enabled: bool = True
    mass_threshold: float = 0.10
    entropy_threshold: float = 0.86
    consecutive_steps: int = 3
    min_horizon: int = 6
    max_horizon: int = 24
    attention_step: int | None = None

    def __post_init__(self):
        if not 0.0 <= self.mass_threshold <= 1.0:
            raise ValueError("mass_threshold must be in [0, 1]")
        if not 0.0 <= self.entropy_threshold <= 1.0:
            raise ValueError("entropy_threshold must be in [0, 1]")
        if type(self.consecutive_steps) is not int or self.consecutive_steps < 1:
            raise ValueError("consecutive_steps must be a positive integer")
        if (
            type(self.min_horizon) is not int
            or type(self.max_horizon) is not int
            or not 1 <= self.min_horizon <= self.max_horizon
        ):
            raise ValueError("expected 1 <= min_horizon <= max_horizon")
        if self.attention_step is not None and (
            type(self.attention_step) is not int or self.attention_step < 0
        ):
            raise ValueError("attention_step must be a nonnegative integer or None")


@dataclass(frozen=True)
class AdaptiveHorizonResult:
    """Selected execution prefix and per-step reference-attention diagnostics."""

    horizon: int
    reference_mass: torch.Tensor
    temporal_entropy: torch.Tensor


def compute_horizon(
    reference_mass: torch.Tensor,
    temporal_entropy: torch.Tensor,
    config: AdaptiveHorizonConfig | None = None,
) -> AdaptiveHorizonResult:
    """Select an execution prefix length from per-action mass m_i and entropy e_i.

    An action position is a truncation candidate when ``m_i < mass_threshold``
    and ``e_i > entropy_threshold``. The first run of ``consecutive_steps``
    candidates starting at zero-based index ``j`` truncates execution to
    ``clip(j, min_horizon, max_horizon)``. If no run qualifies, ``max_horizon``
    (clipped to the chunk length) is executed.
    """
    cfg = AdaptiveHorizonConfig() if config is None else config
    if reference_mass.ndim != 1 or temporal_entropy.shape != reference_mass.shape:
        raise ValueError("reference_mass and temporal_entropy must be 1D with matching length")
    total = int(reference_mass.shape[0])
    upper = min(cfg.max_horizon, total)
    lower = min(cfg.min_horizon, upper)
    if not cfg.enabled:
        return AdaptiveHorizonResult(upper, reference_mass, temporal_entropy)

    candidates = (reference_mass < cfg.mass_threshold) & (
        temporal_entropy > cfg.entropy_threshold
    )
    run = 0
    horizon = upper
    for idx, is_candidate in enumerate(candidates.tolist()):
        if is_candidate:
            run += 1
            if run >= cfg.consecutive_steps:
                start = idx - cfg.consecutive_steps + 1
                horizon = min(max(start, lower), upper)
                break
        else:
            run = 0
    return AdaptiveHorizonResult(horizon, reference_mass, temporal_entropy)


class AdaptiveHorizon:
    """Accumulate post-QK-norm, post-RoPE V->A reference attention across bridge layers."""

    def __init__(
        self,
        *,
        ref_latent_frames: int,
        ref_spatial_tokens: int,
        config: AdaptiveHorizonConfig | None = None,
    ):
        if ref_latent_frames < 1 or ref_spatial_tokens < 1:
            raise ValueError("reference latent frames and spatial tokens must be positive")
        self.ref_latent_frames = int(ref_latent_frames)
        self.ref_spatial_tokens = int(ref_spatial_tokens)
        self.ref_token_count = self.ref_latent_frames * self.ref_spatial_tokens
        self.config = AdaptiveHorizonConfig() if config is None else config
        self._mass_sum: torch.Tensor | None = None
        self._entropy_sum: torch.Tensor | None = None
        self._layer_count = 0

    @torch.no_grad()
    def observe(
        self,
        block_index: int,
        action_queries: torch.Tensor,
        action_keys: torch.Tensor,
        action_mask: torch.Tensor | None,
    ) -> None:
        """Record one bridge layer's reference mass and normalized temporal entropy."""
        del block_index
        if action_queries.shape[0] != 1:
            raise ValueError("AdaptiveHorizon expects batch size 1 during rollout")
        if action_keys.shape[2] < self.ref_token_count:
            raise ValueError("action_keys has fewer tokens than the reference clip")

        scale = 1.0 / math.sqrt(action_queries.shape[-1])
        logits = (
            torch.matmul(action_queries.float(), action_keys.float().transpose(-2, -1))
            * scale
        )
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask[:, None, None, :], float("-inf"))
        probs = torch.softmax(logits, dim=-1)
        ref_probs = probs[0, :, :, : self.ref_token_count].reshape(
            probs.shape[1],
            probs.shape[2],
            self.ref_latent_frames,
            self.ref_spatial_tokens,
        )
        group_mass = ref_probs.sum(dim=-1)  # [heads, actions, G]
        head_mass = group_mass.sum(dim=-1)  # [heads, actions]

        if self.ref_latent_frames > 1:
            q = group_mass / head_mass.unsqueeze(-1).clamp_min(1e-12)
            head_entropy = -(q * q.clamp_min(1e-12).log()).sum(dim=-1) / math.log(
                self.ref_latent_frames
            )
            # Zero-mass heads have undefined reference distribution; clamp safely.
            head_entropy = torch.where(head_mass > 1e-12, head_entropy, torch.zeros_like(head_entropy))
        else:
            head_entropy = torch.zeros_like(head_mass)

        layer_mass = head_mass.mean(dim=0).detach().cpu()
        layer_entropy = head_entropy.mean(dim=0).detach().cpu()
        if self._mass_sum is None:
            self._mass_sum = layer_mass
            self._entropy_sum = layer_entropy
        else:
            self._mass_sum = self._mass_sum + layer_mass
            self._entropy_sum = self._entropy_sum + layer_entropy
        self._layer_count += 1

    def finalize(self) -> AdaptiveHorizonResult:
        if self._layer_count == 0 or self._mass_sum is None or self._entropy_sum is None:
            raise RuntimeError("AdaptiveHorizon recorded no bridge attention layers")
        mean_mass = self._mass_sum / self._layer_count
        mean_entropy = self._entropy_sum / self._layer_count
        return compute_horizon(mean_mass, mean_entropy, self.config)


class ReferenceClock:
    """Track human-demonstration window cursor across closed-loop replanning rounds.

    Each episode starts at ``tau_0 = 0``. After executing ``h_k`` predicted
    actions at ``action_hz`` (10 Hz by default), the cursor advances by
    ``h_k / action_hz`` seconds.
    """

    def __init__(
        self,
        *,
        window_frames: int = 13,
        sample_hz: float = 5.0,
        action_hz: float = 10.0,
        speed_multiplier: float = 1.0,
    ):
        if type(window_frames) is not int or window_frames < 1:
            raise ValueError("window_frames must be a positive integer")
        if sample_hz <= 0 or action_hz <= 0 or speed_multiplier <= 0:
            raise ValueError("sample_hz, action_hz, and speed_multiplier must be positive")
        self.window_frames = window_frames
        self.sample_hz = float(sample_hz)
        self.action_hz = float(action_hz)
        self.speed_multiplier = float(speed_multiplier)
        self.cursor_sec: float = 0.0
        self.round_index: int = 0

    def reset(self, start_sec: float = 0.0) -> None:
        if start_sec < 0:
            raise ValueError("start_sec must be nonnegative")
        self.cursor_sec = float(start_sec)
        self.round_index = 0

    @property
    def window_duration(self) -> float:
        return (self.window_frames - 1) / self.sample_hz

    def advance(self, executed_actions: int) -> float:
        if type(executed_actions) is not int or executed_actions < 0:
            raise ValueError("executed_actions must be a nonnegative integer")
        self.cursor_sec += (executed_actions / self.action_hz) * self.speed_multiplier
        self.round_index += 1
        return self.cursor_sec
