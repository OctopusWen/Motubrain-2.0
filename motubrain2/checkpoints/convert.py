"""Convert a downloaded WAM policy checkpoint to a native Motubrain 2.0 bundle."""

import argparse
import json
import math
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open

from motubrain2.checkpoints.io import split_config, write_config
from motubrain2.inference.sampling import sampling_shifts
from motubrain2.model import ModelConfig, WorldActionModel


def _snapshot_files(source, config):
    if source.is_dir():
        candidates = sorted(source.rglob("*.safetensors"))
        if len(candidates) != 1:
            raise ValueError(
                f"found {len(candidates)} safetensors files in {source}; "
                "pass the specific policy weight file as --source"
            )
        weights = candidates[0]
    elif source.is_file() and source.suffix == ".safetensors":
        weights = source
    else:
        raise ValueError("--source must be a local snapshot or a .safetensors file")

    if config is None:
        directory = weights.parent
        if directory.name == "ckpts":
            directory = directory.parent
        candidates = [
            directory / name
            for name in ("config.yaml", "config.yml", "config.json")
            if (directory / name).is_file()
        ]
        if len(candidates) != 1:
            raise ValueError("pass --config to select the matching architecture")
        config = candidates[0]
    return weights, config


def _snapshot_config(path):
    embodiments = {}
    if path.suffix == ".json":
        values, embodiments = split_config(json.loads(path.read_text()))
        if "model" not in values:
            return ModelConfig(**values), embodiments
        model = values["model"]
    else:
        import yaml

        # Archived configs can include Python tags for training objects. Read
        # only the model's plain configuration. Never construct Python objects.
        with path.open() as stream:
            loader = yaml.SafeLoader(stream)
            try:
                root = loader.get_single_node()
                if not isinstance(root, yaml.MappingNode):
                    raise ValueError("expected a YAML configuration mapping")
                models = [v for k, v in root.value if k.value == "model"]
                if len(models) != 1 or not isinstance(models[0], yaml.MappingNode):
                    raise ValueError("expected one model mapping in --config")
                model = {
                    key.value: loader.construct_object(value, deep=True)
                    for key, value in models[0].value
                    if key.value != "type"
                }
            finally:
                loader.dispose()

    if model.get("history_rope_positions") is not None:
        raise ValueError("custom sparse history rotary positions are unsupported")
    if model.get("multiview_rope_mode") not in ("per_view", "t_offset"):
        raise ValueError("expected per_view or t_offset multiview RoPE layout")
    if model.get("view_embed_mode") != "additive":
        raise ValueError("expected additive view embeddings")
    if any(k in model for k in ("video_rope_axes", "audio_rope_axes")):
        raise ValueError("provide native ModelConfig JSON for custom rotary axes")
    if model.get("adaln_hidden_size") not in (None, model["hidden_size"]):
        raise ValueError("unsupported modulation width")

    head = model["hidden_size_per_attention_head"]
    if head != 128 or head * model["num_attention_heads"] != model["hidden_size"]:
        raise ValueError("provide native ModelConfig JSON for custom attention heads")
    if model["patch_size"] != 1:
        raise ValueError("only single-cell video patches are supported in this layout")
    conditions = model.get("action_conditions", {})
    if set(conditions) - {"geometry"}:
        raise ValueError("only the geometry action condition is supported")
    geometry = conditions.get("geometry", {})
    start, end = model["bridge_layer_range"]
    factor = model["rope_interpolate_factor"]
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError("rope_interpolate_factor must be positive and finite")
    views = model["view_embed_names"]
    if not isinstance(views, list) or not views or len(set(views)) != len(views):
        raise ValueError("expected distinct view embedding names")
    config = ModelConfig(
        video_dim=model["v_in_channels"],
        action_dim=model["action_dim"],
        text_dim=model["text_dim"],
        width=model["hidden_size"],
        heads=model["num_attention_heads"],
        depth=model["num_layers"],
        ffn_dim=model["ffn_hidden_size"],
        mask_embedding=model["action_mask_concat"],
        video_rope=(32, 48, 48),
        action_rope=32,
        action_frequency_scale=1.0 / factor,
        bridge_start=start,
        bridge_end=end,
        directional=model["v2a"],
        view_count=len(views),
        null_text_length=model["caption_length"],
        feature_dim=geometry.get("feature_dim", 0),
        feature_layers=tuple(layer - 1 for layer in sorted(geometry.get("layers", []))),
    )
    return config, embodiments


def _architecture(path):
    return _snapshot_config(path)[0]


_INPUTS = {
    "video_input": "patch_embed",
    "action_input": "a_embed",
    "views": "view_embed",
    "text_input": "c_embed.y_proj",
    "null_text": "c_embed.y_embedding",
    "time_mlp.0": "timestep_embed.linear1",
    "time_mlp.2": "timestep_embed.linear2",
    "video_output.scale": "final_layer.adaln_modulation",
    "video_output.output": "final_layer.linear",
    "action_output.scale": "final_layer.a_adaln_modulation",
    "action_output.output": "final_layer.a_linear",
}
_STREAM_LAYERS = {
    "modulation.1": "adamod.modulate_proj",
    "up": "mlp.linear_fc1",
    "down": "mlp.linear_fc2",
}
_ATTENTION_LAYERS = {
    "qkv": "qkv",
    "projection": "proj",
    "query_norm": "q_layernorm",
    "key_norm": "k_layernorm",
}
_FEATURE_LAYERS = {"input": "embed", "kv": "kv", "key_norm": "k_norm"}


def _checkpoint_key(name):
    """Return the published weight key for a parameter of the native WAM."""
    if not name.startswith("blocks."):
        for prefix, exported in _INPUTS.items():
            if name == prefix or name.startswith(prefix + "."):
                return exported + name[len(prefix) :]
        raise ValueError(f"no published parameter name for {name}")

    _, index, group, rest = name.split(".", 3)
    block = f"vidu_blocks.{index}."
    if group == "features":
        layer, suffix = rest.split(".")
        return f"{block}self_attention.condition_proxies.geometry.{_FEATURE_LAYERS[layer]}.{suffix}"
    if group != "streams":
        raise ValueError(f"no published parameter name for {name}")
    stream, rest = rest.split(".", 1)
    layer, suffix = rest.rsplit(".", 1)
    label = ("x_", "a_", "c_")[int(stream)]
    if layer in _ATTENTION_LAYERS:
        # The original video Q/K normalization keys have no stream prefix.
        if stream == "0" and layer in ("query_norm", "key_norm"):
            label = ""
        return f"{block}self_attention.{label}{_ATTENTION_LAYERS[layer]}.{suffix}"
    return f"{block}{label}{_STREAM_LAYERS[layer]}.{suffix}"


def _weight_names(path, config):
    with torch.device("meta"):
        expected = WorldActionModel(config).state_dict()
    with safe_open(path, framework="pt", device="cpu") as tensors:
        return _checked_names(tensors, expected)


def _checked_names(tensors, expected):
    incoming = set(tensors.keys())
    if incoming == expected.keys():
        names = {key: key for key in expected}
    else:
        names = {_checkpoint_key(key): key for key in expected}
    missing = names.keys() - incoming
    extra = incoming - names.keys()
    if missing or extra:
        raise ValueError(
            f"incompatible weight keys; missing={sorted(missing)[:5]}, "
            f"unexpected={sorted(extra)[:5]}"
        )
    for old, new in names.items():
        tensor = tensors.get_slice(old)
        if tuple(tensor.get_shape()) != tuple(expected[new].shape):
            raise ValueError(
                f"{old} has shape {tensor.get_shape()}, expected {list(expected[new].shape)}"
            )
        if tensor.get_dtype() not in ("BF16", "F16", "F32", "F64"):
            raise ValueError(
                f"unsupported weight dtype for {old}: {tensor.get_dtype()}"
            )
    return names


def load_checkpoint(source):
    """Load an archived checkpoint using its neighboring architecture config."""
    weights, config = _snapshot_files(Path(source), None)
    with torch.device("meta"):
        model = WorldActionModel(_architecture(config))
    with safe_open(weights, framework="pt", device="cpu") as tensors:
        names = _checked_names(tensors, model.state_dict())
        state = {new: tensors.get_tensor(old) for old, new in names.items()}
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()


def _sampling(sampler, steps, video_shift, action_shift):
    if type(steps) is not int or steps <= 0:
        raise ValueError("steps must be a positive integer")
    video_shift, action_shift = sampling_shifts(sampler, video_shift, action_shift)
    return dict(
        solver="cm" if sampler == "consistency" else "euler",
        steps=steps,
        video_shift=video_shift,
        action_shift=action_shift,
    )


def convert(
    source, output, *, config=None, sampler, steps, video_shift=None, action_shift=None
):
    """Export checked weights, preserving tensor bytes and the requested sampler."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    weights, config_path = _snapshot_files(
        Path(source), Path(config) if config else None
    )
    model, embodiments = _snapshot_config(config_path)
    sampling = _sampling(sampler, steps, video_shift, action_shift)
    source_stat = weights.stat()
    names = _weight_names(weights, model)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "bundle"
        staged.mkdir()
        with (
            weights.open("rb") as src,
            (staged / "model.safetensors").open("wb") as dst,
        ):
            # Safetensors offsets are relative to the start of the raw payload.
            # Only rewrite the small JSON header, then stream the original bytes.
            (size,) = struct.unpack("<Q", src.read(8))
            old = json.loads(src.read(size))
            header = json.dumps(
                {new: old[key] for key, new in names.items()}, separators=(",", ":")
            ).encode()
            header += b" " * (-len(header) % 8)
            dst.write(struct.pack("<Q", len(header)))
            dst.write(header)
            shutil.copyfileobj(src, dst, length=8 << 20)
            if src.tell() != source_stat.st_size:
                raise OSError("source weight size changed during conversion")
        after = weights.stat()
        if (
            source_stat.st_ino != after.st_ino
            or source_stat.st_mtime_ns != after.st_mtime_ns
        ):
            raise OSError("source checkpoint changed during conversion")
        write_config(staged, model, embodiments or None, asset_source=config_path.parent)
        (staged / "sampling.json").write_text(json.dumps(sampling, indent=2) + "\n")
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Local snapshot directory or .safetensors policy file",
    )
    parser.add_argument(
        "--config", type=Path, help="Matching snapshot YAML or native ModelConfig JSON"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New native model directory"
    )
    parser.add_argument(
        "--sampler",
        choices=["euler", "consistency"],
        required=True,
        help="Solver used for this checkpoint's evaluation",
    )
    parser.add_argument(
        "--steps", type=int, required=True, help="Denoising steps used with this solver"
    )
    parser.add_argument(
        "--video-shift",
        type=float,
        help="Video time shift (Euler default 1, consistency default 6)",
    )
    parser.add_argument(
        "--action-shift", type=float, help="Action time shift (default 1)"
    )
    args = parser.parse_args()
    convert(**vars(args))


if __name__ == "__main__":
    main()
