"""Frozen multiview geometry features from an upstream Depth Anything 3 checkpoint."""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open


class DA3Encoder:
    """Extract normalized patch tokens at one-based DA3 global-attention layers."""

    def __init__(self, backbone, layers, image_size):
        layers = tuple(layers)
        depth = len(backbone.pretrained.blocks)
        if not layers or any(
            type(layer) is not int
            or not 1 <= layer <= depth
            or backbone.alt_start < 0
            or layer - 1 < backbone.alt_start
            or layer % 2
            for layer in layers
        ):
            raise ValueError("select one-based DA3 global-attention layer numbers")
        if len(image_size) != 2 or any(
            type(n) is not int or n <= 0 or n % 14 for n in image_size
        ):
            raise ValueError(
                "DA3 image_size must be [height, width] in multiples of 14"
            )
        self.image_size = tuple(image_size)
        self.layers = layers
        self.backbone = backbone.requires_grad_(False).eval()

    @classmethod
    def from_pretrained(
        cls,
        model_path_or_id,
        layers,
        *,
        device,
        dtype,
        image_size=(280, 504),
        config_path=None,
        local_files_only=False,
        revision=None,
    ):
        """Load a Hub snapshot, Hub ID, or a local safetensors file with its config."""
        from depth_anything_3.model.dinov2.dinov2 import DinoV2

        path = Path(model_path_or_id)
        if path.is_file():
            weights = path
            config = path.with_name("config.json")
        elif path.is_dir():
            weights, config = path / "model.safetensors", path / "config.json"
        else:
            from huggingface_hub import hf_hub_download

            options = dict(revision=revision, local_files_only=local_files_only)
            weights = hf_hub_download(
                str(model_path_or_id), "model.safetensors", **options
            )
            config = hf_hub_download(str(model_path_or_id), "config.json", **options)
        settings = json.loads(Path(config_path or config).read_text())
        net = settings["config"]["net"]
        # Instantiate the upstream encoder directly to avoid loading depth and camera heads.
        layers = tuple(layers)
        with torch.random.fork_rng(devices=[]):
            encoder = DinoV2(
                name=net["name"],
                out_layers=sorted({n - 1 for n in layers}),
                alt_start=net["alt_start"],
                qknorm_start=net.get("qknorm_start", -1),
                rope_start=net.get("rope_start", -1),
                cat_token=False,
            )
        with safe_open(weights, framework="pt", device="cpu") as f:
            state = {
                name: f.get_tensor("model.backbone." + name)
                for name in encoder.state_dict()
            }
        encoder.load_state_dict(state, strict=True, assign=True)
        return cls(encoder.to(device=device, dtype=dtype), layers, image_size)

    @torch.inference_mode()
    def encode(self, views):
        """Take the last observed RGB frame per view (CHW uint8 in profile order)."""
        if not views:
            raise ValueError("DA3 requires at least one observed camera")
        parameter = next(self.backbone.parameters())
        images = []
        for frame in views:
            if frame.dtype != torch.uint8 or frame.ndim != 3 or frame.size(0) != 3:
                raise ValueError("DA3 expects one uint8 RGB [3,H,W] frame per camera")
            image = frame.to(parameter.device, dtype=torch.float32) / 255 * 2 - 1
            images.append(
                F.interpolate(
                    image[None], self.image_size, mode="bilinear", align_corners=False
                )[0]
            )
        rgb = (torch.stack(images) + 1) * 0.5
        mean = rgb.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = rgb.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        outputs, _ = self.backbone(((rgb - mean) / std).to(parameter.dtype)[None])
        by_layer = dict(zip(sorted(set(self.layers)), outputs, strict=True))
        features = torch.stack([by_layer[n][0][0].flatten(0, 1) for n in self.layers])
        return {
            "features": features.cpu().contiguous(),
            "features_valid": torch.ones(features.size(1), dtype=torch.bool),
        }
