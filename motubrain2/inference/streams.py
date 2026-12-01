"""Schedule independent modal work on two CUDA streams during one prediction."""

from contextlib import contextmanager
from threading import Lock

import torch


def _keep_alive(values, stream):
    for value in values:
        if isinstance(value, torch.Tensor):
            value.record_stream(stream)
        elif isinstance(value, (list, tuple)):
            _keep_alive(value, stream)


class InferenceStreams:
    """Reusable scheduler for sequential requests to an unchanged evaluation model.

    Construct after moving the model to its final CUDA device and dtype. Use
    one instance per concurrent caller. Weights stay resident on the model;
    stream lifetime registration is paid once during construction.
    """

    def __init__(self, model, device, mode):
        if mode not in ("ffn", "all"):
            raise ValueError("multistream mode must be ffn or all")
        device = torch.device(device)
        if device.type != "cuda" or model.training or torch.is_grad_enabled():
            raise ValueError(
                "multiple streams require CUDA inference with gradients disabled"
            )
        if hasattr(model, "_orig_mod"):
            raise ValueError("select either full-model compilation or multiple streams")
        if mode == "all" and not model.config.directional:
            raise ValueError("all-stage overlap requires directional action attention")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.model = model
        self.mode = mode
        self.device = device
        self._lock = Lock()
        self._caller = None
        self.side = torch.cuda.Stream(device=device)
        # Modules only store their weights. Temporary activations are tracked
        # where they cross a stream boundary below.
        for parameter in model.parameters():
            if parameter.device != device:
                raise ValueError(
                    "all denoiser parameters must share the selected CUDA device"
                )
            parameter.record_stream(self.side)

    @contextmanager
    def request(self, model, device):
        if model is not self.model or device != self.device:
            raise ValueError("the scheduler belongs to a different model or device")
        if model.training or torch.is_grad_enabled():
            raise ValueError(
                "staged execution requires eval mode and disabled gradients"
            )
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("the scheduler already has an active request")
        try:
            self._caller = torch.cuda.current_stream(device)
            yield
        finally:
            self._caller = None
            self._lock.release()

    def stage(self, name, fn, jobs):
        launch = self._caller
        if launch is None or torch.cuda.current_stream(self.device) != launch:
            raise RuntimeError(
                "run staged operations in the caller's active inference request"
            )
        if self.mode == "ffn" and name != "ffn":
            return [fn(*job) for job in jobs]
        jobs = iter(jobs)
        self.side.wait_stream(launch)
        # The visual path stays on the caller. The other modalities queue
        # in order on the side stream and produce tensors for the next stage.
        try:
            result = [fn(*next(jobs))]
            with torch.cuda.stream(self.side):
                for job in jobs:
                    _keep_alive(job[1:], self.side)
                    value = fn(*job)
                    _keep_alive((value,), launch)
                    result.append(value)
        finally:
            launch.wait_stream(self.side)
        return result
