"""Select episode frames for the two sparse causal Wan history formats."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SparseHistory:
    encoding: str
    frame_stride: int

    def __post_init__(self):
        if self.encoding not in ("causal_5_to_2", "causal_9_to_3"):
            raise ValueError("unsupported sparse history encoding")
        if type(self.frame_stride) is not int or self.frame_stride <= 0:
            raise ValueError("history frame_stride must be a positive integer")

    @property
    def rgb_frames(self):
        return 5 if self.encoding == "causal_5_to_2" else 9

    @property
    def latent_frames(self):
        return (self.rgb_frames - 1) // 4 + 1

    def indices(self, current):
        """Frame zero anchors the episode. Sample earlier observations oldest first."""
        if type(current) is not int or current < 0:
            raise ValueError("current episode frame must be a nonnegative integer")
        steps_back = range(self.rgb_frames - 1, 0, -1)
        return [0, *(max(0, current - n * self.frame_stride) for n in steps_back)]
