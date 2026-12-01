"""Architecture parameters stored with Motubrain weights."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    video_dim: int  # channels in one flattened video latent patch
    action_dim: int
    text_dim: int
    width: int
    heads: int
    depth: int
    ffn_dim: int
    time_dim: int = 256
    mask_embedding: bool = True
    video_rope: tuple[int, int, int] = (4, 6, 6)
    action_rope: int = 4
    rope_base: float = 256.0
    action_frequency_scale: float = 1.0
    bridge_start: int = 0
    bridge_end: int | None = None
    directional: bool = True
    view_count: int = 0
    null_text_length: int = 0
    feature_dim: int = 0
    feature_layers: tuple[int, ...] = ()
    ffn_activation: str = "swiglu"
    zero_condition_time: bool = False  # Observed video frames and text use timestep zero.

    def __post_init__(self):
        if self.ffn_activation not in ("swiglu", "reglu"):
            raise ValueError("ffn_activation must be swiglu or reglu")
        if type(self.zero_condition_time) is not bool:
            raise ValueError("zero_condition_time must be a boolean")
        if (
            min(
                self.width,
                self.heads,
                self.depth,
                self.ffn_dim,
                self.video_dim,
                self.action_dim,
                self.text_dim,
                self.time_dim,
            )
            < 1
        ):
            raise ValueError("model dimensions must be positive")
        if self.width % self.heads or self.time_dim % 2:
            raise ValueError(
                "width must be divisible by heads and time_dim must be even"
            )
        if len(self.video_rope) != 3 or any(
            n < 0 or n % 2 for n in (*self.video_rope, self.action_rope)
        ):
            raise ValueError("rotary axis widths must be nonnegative and even")
        if max(sum(self.video_rope), self.action_rope) > self.width // self.heads:
            raise ValueError("rotary dimensions exceed head width")
        end = self.depth if self.bridge_end is None else self.bridge_end
        if not 0 <= self.bridge_start < end <= self.depth:
            raise ValueError("bridge range must be inside the transformer")
        if min(self.view_count, self.null_text_length, self.feature_dim) < 0:
            raise ValueError("optional embedding dimensions must be nonnegative")
        if bool(self.feature_layers) != bool(self.feature_dim):
            raise ValueError("provide both feature_dim and feature_layers")
        if len(set(self.feature_layers)) != len(self.feature_layers) or any(
            index < 0 or index >= self.depth for index in self.feature_layers
        ):
            raise ValueError(
                "feature_layers must contain distinct zero-based block indices"
            )
        if self.rope_base <= 0 or self.action_frequency_scale <= 0:
            raise ValueError("rotary frequencies must be positive")
