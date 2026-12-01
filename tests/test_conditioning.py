import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from motubrain2.checkpoints.io import load_model, save_bundle
from motubrain2.inference.dit_cache import DiTCacheConfig
from motubrain2.inference.policy import RawPolicy
from motubrain2.inference.sampling import sample, sampling_options
from motubrain2.model import ModelConfig, WorldActionModel


@pytest.mark.parametrize("activation", ["reglu", "swiglu"])
@pytest.mark.parametrize("zero_time", [False, True])
def test_checkpoint_drives_frame_and_text_time(tmp_path, activation, zero_time):
    config = ModelConfig(2, 3, 5, 32, 2, 1, 24, ffn_activation=activation,
                         zero_condition_time=zero_time)
    source = WorldActionModel(config)
    bundle = tmp_path / "model"
    save_bundle(config, source.state_dict(), bundle)
    model = load_model(bundle)
    assert model.config.zero_condition_time is zero_time
    assert model.blocks[0].streams[0].ffn_activation == activation
    batch = {
        "video": torch.randn(1, 4, 2), "observed": torch.tensor([[True, False, True, False]]),
        "view_ids": torch.tensor([[0, 0, 1, 1]]),
        "video_positions": torch.tensor([[[0, 0, 0], [1, 0, 0], [0, 0, 0], [1, 0, 0]]]),
        "text": torch.ones(1, 2, 5), "text_valid": torch.ones(1, 2, dtype=torch.bool),
        "action_valid": torch.ones(1, 2, 3, dtype=torch.bool),
    }
    inputs = []

    def capture(_, args):
        inputs.append(args[1])

    handle = model.blocks[0].register_forward_pre_hook(capture)
    try:
        video, _ = sample(model, batch, torch.zeros_like(batch["video"]), torch.zeros(1, 2, 3), steps=1)
    finally:
        handle.remove()
    tv, ta, tc = inputs[0]
    if zero_time:
        expected = model.time_embedding(torch.tensor([0., 1., 0., 1.]))
        torch.testing.assert_close(tv.expand(tv.values)[0], expected)
        torch.testing.assert_close(tc, model.time_embedding(torch.zeros(1)))
        assert ta.shape == (1, 2, 32)
    else:
        torch.testing.assert_close(tc, tv)
        assert tv.shape == ta.shape == (1, 32)
    assert torch.equal(video[batch["observed"]], batch["video"][batch["observed"]])


@pytest.mark.parametrize(("fields", "expected"), [
    ({}, ("swiglu", False)),
    ({"ffn_activation": "reglu"}, ("reglu", False)),
    ({"zero_condition_time": True}, ("swiglu", True)),
    ({"ffn_activation": "reglu", "zero_condition_time": True}, ("reglu", True)),
])
def test_bundle_defaults_are_independent(tmp_path, fields, expected):
    config = ModelConfig(2, 3, 5, 32, 2, 1, 24)
    bundle = tmp_path / "bundle"
    save_bundle(config, WorldActionModel(config).state_dict(), bundle)
    path = bundle / "config.json"
    full_config = json.loads(path.read_text())
    del full_config["ffn_activation"], full_config["zero_condition_time"]
    path.write_text(json.dumps({**full_config, **fields}))
    restored = load_model(bundle).config
    assert (restored.ffn_activation, restored.zero_condition_time) == expected


@pytest.mark.parametrize("zero_time", [False, True])
def test_archive_uses_saved_recipe_for_cache(tmp_path, zero_time):
    config = ModelConfig(2, 3, 5, 32, 2, 1, 24, zero_condition_time=zero_time)
    (tmp_path / "config.json").write_text(json.dumps(asdict(config)))
    archive = tmp_path / "ckpts" / "model.safetensors"
    archive.parent.mkdir()
    archive.touch()
    assert sampling_options(archive, sampler="consistency")["steps"] == 4
    recipe = {"solver": "euler", "steps": 30, "video_shift": 6, "action_shift": 1}
    (tmp_path / "sampling.json").write_text(json.dumps(recipe))
    sampling = sampling_options(archive)
    assert sampling == sampling_options(tmp_path)
    policy = RawPolicy(SimpleNamespace(config=config), None, "cpu", sampling)
    assert policy.dit_cache == DiTCacheConfig.for_recipe(None, sampling)


@pytest.mark.parametrize(("depth", "width", "heads", "ffn_dim", "count"), [
    (24, 4096, 32, 10880, 255), (26, 2560, 20, 6912, 275),
])
def test_mxfp8_targets_follow_checkpoint_depth(depth, width, heads, ffn_dim, count):
    from motubrain2.inference.mxfp8_bundle import target_names

    config = ModelConfig(video_dim=48, action_dim=55, text_dim=3584, depth=depth,
                         width=width, heads=heads, ffn_dim=ffn_dim, feature_dim=1024,
                         feature_layers=(9, 11, 13, 15, 17, 19, 21, 23))
    with torch.device("meta"):
        model = WorldActionModel(config)
    names = target_names(model)
    assert len(names) == len(set(names)) == count
    assert f"blocks.{depth - 1}.streams.0.qkv" in names
