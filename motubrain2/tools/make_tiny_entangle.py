"""Create a self-contained offline distilled Entangle example with random weights."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from diffusers import AutoencoderKLWan
from PIL import Image, ImageDraw
from safetensors.torch import save_file

from motubrain2.checkpoints.io import save_bundle
from motubrain2.model import ModelConfig, WorldActionModel

REF_FRAMES = 5  # 5 RGB frames -> F_c = 2 Wan latent frames
TARGET_HW = (48, 32)  # 3x2 latent grid covering all three stitched camera regions
ACTION_STEPS = 8


def _tiny_config() -> ModelConfig:
    return ModelConfig(
        video_dim=4,
        action_dim=6,
        text_dim=12,
        width=32,
        heads=2,
        depth=2,
        ffn_dim=48,
        time_dim=16,
        mask_embedding=True,
        video_rope=(4, 6, 6),
        action_rope=4,
        rope_base=256.0,
        action_frequency_scale=0.125,
        bridge_start=1,
        bridge_end=2,
        directional=True,
        view_count=3,
        null_text_length=4,
    )


def _save_tiny_wan(directory: Path, config: ModelConfig) -> None:
    width = config.video_dim
    wan = AutoencoderKLWan(
        base_dim=8,
        z_dim=width,
        dim_mult=[1, 1, 1, 1],
        num_res_blocks=1,
        temperal_downsample=[False, True, True],
        latents_mean=[0.0] * width,
        latents_std=[1.0] * width,
        is_residual=True,
        patch_size=2,
        in_channels=12,
        out_channels=12,
        scale_factor_temporal=4,
        scale_factor_spatial=16,
    )
    wan.save_pretrained(directory / "wan")


def _save_entangle_observation(directory: Path, config: ModelConfig) -> None:
    ref_paths = []
    for i in range(REF_FRAMES):
        img = Image.new("RGB", (32, 32), "#1c2430")
        draw = ImageDraw.Draw(img)
        draw.rectangle((4 + i * 4, 10, 12 + i * 4, 20), fill="#e06040")
        name = f"ref_{i:02d}.png"
        img.save(directory / name)
        ref_paths.append(name)

    cam_names = ("head_camera", "left_camera", "right_camera")
    colors = ("#223042", "#26362d", "#36282a")
    cameras = {}
    for cam, bg in zip(cam_names, colors):
        img = Image.new("RGB", (32, 32), bg)
        ImageDraw.Draw(img).rectangle((8, 8, 20, 20), fill="#eab308")
        filename = f"{cam}.png"
        img.save(directory / filename)
        cameras[cam] = [filename]

    save_file(
        {"text": torch.randn(1, config.text_dim, dtype=torch.bfloat16)},
        directory / "pad_caption.safetensors",
    )

    observation = {
        "reference_video": ref_paths,
        "cameras": cameras,
    }
    profile = {
        "stitched_resolution": list(TARGET_HW),
        "stitched_native_hw": list(TARGET_HW),
        "reference_frames": REF_FRAMES,
        "reference_hz": 5.0,
        "action_hz": 10.0,
        "default_caption": "pad_caption.safetensors",
        "views": [
            {"name": "cam_high", "source": "head_camera", "view_id": 0},
            {"name": "cam_left_wrist", "source": "left_camera", "view_id": 1},
            {"name": "cam_right_wrist", "source": "right_camera", "view_id": 2},
        ],
        "latent_frames": 2,
        "observed_frames": 1,
        "action_steps": ACTION_STEPS,
        "action": {
            "fields": [
                {
                    "name": "controls",
                    "kind": "linear",
                    "width": config.action_dim,
                    "model_offset": 0,
                }
            ]
        },
    }
    for name, item in (("observation", observation), ("profile", profile)):
        (directory / f"{name}.json").write_text(
            json.dumps(item, indent=2) + "\n", encoding="utf-8"
        )


def create_tiny_entangle(directory: Path) -> None:
    """Create a tiny four-step distilled Entangle bundle, Wan VAE, and observation."""
    directory = Path(directory).resolve()
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    config = _tiny_config()
    torch.manual_seed(42)
    weights = WorldActionModel(config).state_dict()
    with TemporaryDirectory(dir=directory.parent) as temporary:
        root = Path(temporary) / "entangle"
        root.mkdir()
        save_bundle(
            config,
            weights,
            root / "model",
            sampling={
                "solver": "cm",
                "steps": 4,
                "video_shift": 5.0,
                "action_shift": 1.0,
            },
        )
        _save_tiny_wan(root, config)
        _save_entangle_observation(root, config)
        root.rename(directory)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New output directory")
    args = parser.parse_args()
    create_tiny_entangle(args.directory)
    print(f"Created tiny distilled Entangle bundle and observation in {args.directory.resolve()}")


if __name__ == "__main__":
    main()
