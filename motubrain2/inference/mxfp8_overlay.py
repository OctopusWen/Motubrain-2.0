"""Portable CUTLASS MXFP8 overlay for the WAM video stream."""

import argparse
import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch

from motubrain2.inference.mxfp8 import VIDEO_LINEARS, quantize_video_layers
from motubrain2.checkpoints.io import load_model


FORMAT = "motubrain-video-cutlass-mxfp8-v1"


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _names(model):
    return [
        f"blocks.{index}.streams.0.{name}"
        for index in range(len(model.blocks))
        for name in VIDEO_LINEARS
    ]


def export_overlay(bundle, output, device="cuda"):
    """Create a new overlay; never modify or overwrite the source bundle."""
    bundle, output = Path(bundle), Path(output)
    if output.exists():
        raise FileExistsError(output)
    if torch.device(device).type != "cuda":
        raise ValueError("MXFP8 export requires CUDA")
    source = bundle / "model.safetensors"
    source_hash = _sha256(source)
    model = load_model(bundle).eval().to(device=device, dtype=torch.bfloat16)
    quantize_video_layers(model)
    tensors = {}
    for name in _names(model):
        parts = name.split(".")
        layer = getattr(model.blocks[int(parts[1])].streams[0], parts[-1])
        tensors[f"{name}.qweight"] = layer.qweight.cpu().contiguous()
        tensors[f"{name}.scale"] = layer.scale.view(torch.uint8).cpu().contiguous()
    if _sha256(source) != source_hash:
        raise RuntimeError("source checkpoint changed during MXFP8 export")
    output.mkdir(parents=True, exist_ok=False)
    artifact = output / "weights.safetensors"
    save_file(tensors, artifact)
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "format": FORMAT,
                "base_sha256": source_hash,
                "artifact_sha256": _sha256(artifact),
                "weight_count": len(tensors) // 2,
                "scale_layout": "Blackwell Swizzle32x4x4",
            },
            indent=2,
        )
        + "\n"
    )
    return output


def load_overlay(bundle, output, model, device):
    """Validate an overlay before replacing any model modules."""
    bundle, output = Path(bundle), Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    artifact = output / "weights.safetensors"
    if manifest.get("format") != FORMAT:
        raise ValueError("unsupported MXFP8 overlay format")
    if manifest.get("base_sha256") != _sha256(bundle / "model.safetensors"):
        raise ValueError("MXFP8 overlay belongs to another checkpoint")
    if manifest.get("artifact_sha256") != _sha256(artifact):
        raise ValueError("MXFP8 overlay checksum mismatch")
    tensors = load_file(artifact, device="cpu")
    names = _names(model)
    expected = {f"{name}.{suffix}" for name in names for suffix in ("qweight", "scale")}
    if set(tensors) != expected:
        raise ValueError("MXFP8 overlay has missing or unexpected weights")
    packed = {
        name: (
            tensors[f"{name}.qweight"].to(device),
            tensors[f"{name}.scale"].view(torch.float8_e8m0fnu).to(device),
        )
        for name in names
    }
    return quantize_video_layers(model, packed=packed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print(export_overlay(args.model, args.output, args.device))


if __name__ == "__main__":
    main()
