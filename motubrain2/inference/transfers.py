"""CPU/GPU transfers for one inference request."""

import torch


def upload(example, device, *, asynchronous=False):
    device = torch.device(device)
    if asynchronous and device.type != "cuda":
        raise ValueError("asynchronous transfers require CUDA")
    batch = {}
    for name, value in example.items():
        value = value.unsqueeze(0)
        if asynchronous:
            # Own a snapshot so the producer may immediately reuse its CPU tensor.
            host = torch.empty_like(value, device="cpu", pin_memory=True)
            host.copy_(value)
            batch[name] = host.to(device, non_blocking=True)
        else:
            batch[name] = value.to(device)
    return batch


def download(outputs, rotation_errors=None, *, asynchronous=False):
    """Publish completed CPU results after checking request-local rotations."""
    values = dict(outputs)
    if rotation_errors is not None:
        values["_rotation_errors"] = rotation_errors
    if asynchronous:
        device = next(iter(values.values())).device
        if device.type != "cuda" or any(x.device != device for x in values.values()):
            raise ValueError("asynchronous outputs must share a CUDA device")
        host = {}
        stream = torch.cuda.current_stream(device)
        try:
            for name, tensor in values.items():
                dest = torch.empty_like(tensor, device="cpu", pin_memory=True)
                host[name] = dest
                dest.copy_(tensor, non_blocking=True)
        finally:
            # Covers empty outputs and partially queued requests on exceptions.
            stream.synchronize()
    else:
        host = {name: tensor.cpu() for name, tensor in values.items()}
    flags = host.pop("_rotation_errors", None)
    if flags is not None:
        invalid = torch.nonzero(flags).flatten().tolist()
        if invalid:
            raise ValueError(f"unit quaternion group {invalid[0]} is invalid")
    return host
