import argparse
import json
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

from motubrain2.data.raw import RawProcessor
from motubrain2.inference.__main__ import add_policy_options
from motubrain2.inference.mxfp8_bundle import FORMAT, load_bundle, sha256, target_names
from motubrain2.inference.policy import RawPolicy
from motubrain2.model import ModelConfig, WorldActionModel


def test_complete_mxfp8_bundle_loads_from_meta_and_checks_manifest(tmp_path):
    config = ModelConfig(
        video_dim=128, action_dim=128, text_dim=128, width=128, heads=1,
        depth=1, ffn_dim=128, video_rope=(0, 0, 0), action_rope=0,
        bridge_start=0, bridge_end=1,
    )
    (tmp_path / "config.json").write_text(json.dumps(config.__dict__))
    (tmp_path / "sampling.json").write_text(json.dumps({"solver": "euler", "steps": 2}))
    original = WorldActionModel(config).to(torch.bfloat16).eval()
    targets = target_names(original, enforce_base=False)
    assert len(targets) == 9
    target_weights = {name + ".weight" for name in targets}
    weights = {}
    for key, value in original.state_dict().items():
        if key in target_weights:
            name = key.removesuffix(".weight")
            weights[name + ".qweight"] = value.to(torch.float8_e4m3fn).contiguous()
            weights[name + ".scale"] = torch.full(
                (value.shape[0], value.shape[1] // 32), 127, dtype=torch.uint8
            )
        else:
            weights[key] = value.contiguous()
    artifact = tmp_path / "model-mxfp8.safetensors"
    save_file(weights, artifact)
    manifest = {
        "format": FORMAT,
        "artifact_sha256": sha256(artifact),
        "config_sha256": sha256(tmp_path / "config.json"),
        "sampling_sha256": sha256(tmp_path / "sampling.json"),
        "linear_count": len(targets),
        "quantized_linears": targets,
        "tensor_count": len(weights),
        "tensor_dtypes": {key: str(value.dtype) for key, value in weights.items()},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))

    restored = load_bundle(tmp_path, device="cpu", enforce_base=False)
    assert set(restored.state_dict()) == set(weights)
    assert all(restored.get_submodule(name)._packed_scale is not None for name in targets)
    for key, value in original.state_dict().items():
        if key not in target_weights:
            actual = restored.state_dict()[key]
            assert torch.equal(actual.view(torch.uint8), value.view(torch.uint8))

    manifest["quantized_linears"] = targets[1:]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="target names"):
        load_bundle(tmp_path, device="cpu", enforce_base=False)


def test_mxfp8_requires_its_own_weights(tmp_path):
    (tmp_path / "model.safetensors").touch()
    with pytest.raises(FileNotFoundError, match=r"model-mxfp8\.safetensors"):
        load_bundle(tmp_path, device="cpu", enforce_base=False)


def _parse_policy_args(tmp_path, *flags):
    profile = tmp_path / "profile.json"
    profile.write_text("{}")
    parser = argparse.ArgumentParser()
    add_policy_options(parser)
    return parser.parse_args([
        "--model", str(tmp_path), "--profile", str(profile), "--device", "cpu",
        "--wan", "unused", "--text-encoder", "unused", *flags,
    ])


@pytest.mark.parametrize(("flags", "quantized"), [
    (None, False),
    ([], False),
    (["--mxfp8"], True),
])
def test_policy_selects_standalone_weights_only_by_flag(tmp_path, flags, quantized):
    for name in ("model.safetensors", "model-mxfp8.safetensors"):
        (tmp_path / name).touch()
    args = _parse_policy_args(tmp_path, *(flags or []))
    assert args.mxfp8 is quantized
    # The LeRobot policy worker receives model paths as JSON strings.
    args = argparse.Namespace(**json.loads(json.dumps(vars(args), default=str)))
    if flags is None:
        del args.mxfp8  # Existing Python callers omit the new option entirely.
    with (
        patch("motubrain2.inference.policy.load_model") as standard,
        patch("motubrain2.inference.mxfp8_bundle.load_bundle") as standalone,
        patch.object(RawProcessor, "from_options"),
    ):
        RawPolicy.from_options(args)
        selected, unused = (standalone, standard) if quantized else (standard, standalone)
        selected.assert_called_once()
        unused.assert_not_called()


@pytest.mark.parametrize("flags", [["--video-mxfp8"], ["--video-mxfp8-overlay", "unused"]])
def test_policy_cli_rejects_legacy_video_flags(tmp_path, flags, capsys):
    with pytest.raises(SystemExit) as error:
        _parse_policy_args(tmp_path, *flags)
    assert error.value.code == 2
    assert f"unrecognized arguments: {flags[0]}" in capsys.readouterr().err


@pytest.mark.parametrize("with_overlay", [False, True])
def test_python_video_mxfp8_options_still_select_video_quantization(tmp_path, with_overlay):
    args = _parse_policy_args(tmp_path)
    del args.mxfp8
    args.device = "cuda"
    args.video_mxfp8 = True
    args.video_mxfp8_overlay = tmp_path / "overlay" if with_overlay else None
    with (
        patch("motubrain2.inference.policy.load_model") as load_model,
        patch("motubrain2.inference.mxfp8.quantize_video_layers") as quantize,
        patch("motubrain2.inference.mxfp8_overlay.load_overlay") as load_overlay,
        patch.object(RawProcessor, "from_options"),
        patch.object(RawPolicy, "__init__", return_value=None),
    ):
        RawPolicy.from_options(args)
        load_model.assert_called_once_with(args.model)
        model = load_model.return_value.eval.return_value.to.return_value
        if with_overlay:
            load_overlay.assert_called_once_with(args.model, args.video_mxfp8_overlay, model, args.device)
            quantize.assert_not_called()
        else:
            quantize.assert_called_once_with(model)
            load_overlay.assert_not_called()
