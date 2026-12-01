"""Direct loader for standalone Motubrain DiT MXFP8 bundles."""

import hashlib
import json
from pathlib import Path

from safetensors.torch import load_file
import torch
from torch import nn

from motubrain2.checkpoints.io import split_config
from motubrain2.inference.mxfp8 import MXFP8Linear
from motubrain2.model import ModelConfig, WorldActionModel


FORMAT = "motubrain-dit-cutlass-mxfp8-v2"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(16 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def target_names(model, *, enforce_base=True):
    """List quantized DiT linears. Older offline exporters pass `enforce_base`."""
    config = model.config
    names = []
    for index in range(config.depth):
        prefix = f"blocks.{index}."
        names.extend(prefix + f"streams.0.{name}" for name in (
            "qkv", "projection", "up", "down"
        ))
        names.extend(prefix + f"streams.{stream}.modulation.1" for stream in range(3))
        names.extend((prefix + "streams.1.up", prefix + "streams.2.qkv"))
        if index != config.depth - 1:
            names.append(prefix + "streams.2.up")
        if index in config.feature_layers:
            names.extend((prefix + "features.input", prefix + "features.kv"))
    for name in names:
        layer = model.get_submodule(name)
        if not isinstance(layer, nn.Linear) or any(dim % 128 for dim in layer.weight.shape):
            raise ValueError(f"{name} is not an aligned Linear")
    return names


def load_bundle(directory, *, device="cuda", enforce_base=True):
    """Construct on meta and load MXFP8 weights without a BF16 DiT on GPU."""
    directory = Path(directory)
    artifact = directory / "model-mxfp8.safetensors"
    if not artifact.is_file():
        raise FileNotFoundError(f"--mxfp8 requires {artifact}")
    target = torch.device(device)
    if enforce_base and (
        target.type != "cuda" or not torch.cuda.is_available()
        or torch.cuda.get_device_capability(target)[0] < 10
    ):
        raise ValueError("offline MXFP8 inference requires a Blackwell CUDA GPU")
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("format") != FORMAT:
        raise ValueError("unsupported MXFP8 bundle format")
    for filename, field in (
        (artifact.name, "artifact_sha256"),
        ("config.json", "config_sha256"),
        ("sampling.json", "sampling_sha256"),
    ):
        if manifest.get(field) != sha256(directory / filename):
            raise ValueError(f"MXFP8 bundle checksum mismatch: {filename}")
    architecture, _ = split_config(json.loads((directory / "config.json").read_text()))
    config = ModelConfig(**architecture)
    with torch.device("meta"):
        model = WorldActionModel(config)
    names = target_names(model)
    if manifest.get("linear_count") != len(names):
        raise ValueError("MXFP8 target count mismatch")
    if manifest.get("quantized_linears") != names:
        raise ValueError("MXFP8 target names mismatch")
    for name in names:
        layer = model.get_submodule(name)
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent), leaf, MXFP8Linear.from_canonical(
            layer.in_features, layer.out_features, bias=layer.bias is not None
        ))
    expected = model.state_dict()
    weights = load_file(artifact, device="cpu")
    declared = manifest.get("tensor_dtypes")
    if (set(weights) != set(expected) or manifest.get("tensor_count") != len(expected)
        or not isinstance(declared, dict) or set(declared) != set(expected)):
        raise ValueError("MXFP8 bundle has missing or unexpected tensor keys")
    for key, value in weights.items():
        if value.shape != expected[key].shape or str(value.dtype) != declared[key]:
            raise ValueError(f"MXFP8 tensor shape or dtype mismatch: {key}")
        if key.endswith(".qweight") and value.dtype != torch.float8_e4m3fn:
            raise ValueError(f"invalid qweight dtype: {key}")
        if key.endswith(".scale") and key.removesuffix(".scale") in names and value.dtype != torch.uint8:
            raise ValueError(f"invalid scale dtype: {key}")
    model.load_state_dict(weights, strict=True, assign=True)
    del weights
    model = model.eval().to(device=target)
    for name in names:
        model.get_submodule(name).pack_canonical_scale()
    return model
