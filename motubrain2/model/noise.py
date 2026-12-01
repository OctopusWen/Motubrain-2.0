"""Gaussian noise in camera latent coordinates."""

import torch


def video_noise(video, view_ids, generator):
    """Draw channel-first noise per camera and return it in packed token order."""
    width = video.shape[-1]
    if view_ids is None:
        return torch.randn(
            width,
            len(video),
            device=video.device,
            dtype=video.dtype,
            generator=generator,
        ).T
    cameras, counts = view_ids.unique_consecutive(return_counts=True)
    runs = cameras.tolist()
    if len(set(runs)) == len(runs):
        return torch.cat(
            [
                torch.randn(
                    width,
                    n,
                    device=video.device,
                    dtype=video.dtype,
                    generator=generator,
                ).T
                for n in counts.tolist()
            ]
        )
    # A custom token layout may interleave cameras. Preserve the original token order.
    result = torch.empty_like(video)
    for camera in dict.fromkeys(runs):
        rows = (view_ids == camera).nonzero().flatten()
        noise = torch.randn(
            width,
            len(rows),
            device=video.device,
            dtype=video.dtype,
            generator=generator,
        )
        result.index_copy_(0, rows, noise.T)
    return result
