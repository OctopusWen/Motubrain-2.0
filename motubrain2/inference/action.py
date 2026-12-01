"""Optional affine decoding for normalized actions at the inference boundary."""

import torch


class ActionDecoder:
    """Prepare static operands once for a particular device and model action space.

    A profile has per-coordinate `center` and `scale`, and may declare an
    ordered list of `output_indices`. Optional `unit_quaternions` are groups
    of four indices into the selected output. Rotation units are preserved.
    """

    def __init__(self, profile, dim, device):
        def vector(key):
            x = torch.as_tensor(profile[key], dtype=torch.float32, device="cpu")
            if x.shape != (dim,) or not torch.isfinite(x).all():
                raise ValueError(f"{key} must contain {dim} finite values")
            return x

        center, scale = vector("center"), vector("scale")
        if not (scale > 0).all():
            raise ValueError("profile scales must be positive")
        indices = profile.get("output_indices", list(range(dim)))
        if any(type(i) is not int or not 0 <= i < dim for i in indices) or len(
            set(indices)
        ) != len(indices):
            raise ValueError("output_indices must be distinct model coordinates")
        groups = profile.get("unit_quaternions", [])
        for group in groups:
            if (
                len(group) != 4
                or any(type(i) is not int or not 0 <= i < len(indices) for i in group)
                or len(set(group)) != 4
            ):
                raise ValueError(
                    "each unit quaternion refers to four distinct output coordinates"
                )
        self.indices = torch.tensor(indices, dtype=torch.int64, device=device)
        self.center = center[indices].to(device)
        self.scale = scale[indices].to(device)
        self.groups = torch.tensor(groups, dtype=torch.int64, device=device).reshape(
            -1, 4
        )

    def decode(self, actions, valid):
        """Return decoded coordinates, validity, and one error flag per rotation."""
        if (
            actions.ndim < 2
            or valid.shape != actions.shape
            or valid.dtype != torch.bool
        ):
            raise ValueError(
                "expected batched action coordinates and a matching boolean validity mask"
            )
        x = actions.index_select(-1, self.indices)
        mask = valid.index_select(-1, self.indices)
        decoded = (x.float() * self.scale + self.center).masked_fill(~mask, 0)
        if not self.groups.numel():
            return decoded, mask, None
        rotation = decoded[..., self.groups]
        active = mask[..., self.groups]
        norm = torch.linalg.vector_norm(rotation, dim=-1)
        invalid = active.any(-1) & (
            ~active.all(-1) | ~torch.isfinite(norm) | ((norm - 1).abs() > 1e-4)
        )
        bad_groups = invalid.flatten(0, -2).any(dim=0)
        return decoded, mask, bad_groups
