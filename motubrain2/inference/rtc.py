"""Controller-space constraints for real-time chunking during inference."""

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class TrainRTC:
    """An optional prior waypoint, the subsequent actions, and their lock count."""

    anchor: torch.Tensor | np.ndarray | None
    future: torch.Tensor | np.ndarray
    delay: int

    def prefix(self, wire_dim, action_steps):
        if type(self.delay) is not int or self.delay < 0:
            raise ValueError("RTC delay must be a nonnegative integer")
        future = torch.as_tensor(self.future, dtype=torch.float64)
        if future.ndim != 2 or future.size(1) != wire_dim or not future.isfinite().all():
            raise ValueError(f"RTC future actions must be finite with shape [N, {wire_dim}]")
        anchor = self.anchor
        if anchor is not None:
            anchor = torch.as_tensor(anchor, dtype=torch.float64)
            if anchor.shape != (wire_dim,) or not anchor.isfinite().all() or not len(future):
                raise ValueError(f"RTC anchor must be a finite [{wire_dim}] pose with future actions")
        return anchor, future[: min(self.delay, len(future), action_steps)]
