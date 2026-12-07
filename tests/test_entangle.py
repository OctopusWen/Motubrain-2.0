"""Unit and integration tests for distilled Entangle human-video ICL inference."""

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from motubrain2.checkpoints.convert import convert
from motubrain2.checkpoints.io import load_model
from motubrain2.entangle.horizon import (
    AdaptiveHorizon,
    AdaptiveHorizonConfig,
    ReferenceClock,
    compute_horizon,
)
from motubrain2.entangle.policy import EntanglePolicy, read_entangle_observation
from motubrain2.entangle.sampling import entangle_sampling_options, sample_entangle
from motubrain2.entangle.video import (
    STITCHED_RESOLUTION,
    encode_entangle_videos,
    sample_timestamps,
    select_nearest_frame_indices,
    split_stitched_frame,
    stitch_target_frame,
    stitched_view_ids,
    top_letterbox_reference,
)
from motubrain2.model import ModelConfig, WorldActionModel
from motubrain2.tools.make_tiny_entangle import create_tiny_entangle


class _StubVideoEncoder:
    """Minimal Wan-like video encoder stub with spatial stride 16 and temporal stride 4."""

    spatial_stride = 16
    temporal_stride = 4

    def __init__(self, channels=4):
        self.channels = channels

    def _encode_clip(self, frames: torch.Tensor) -> torch.Tensor:
        t, _, h, w = frames.shape
        latent_t = 1 + (t - 1) // self.temporal_stride
        latent_h = h // self.spatial_stride
        latent_w = w // self.spatial_stride
        mean_val = frames.float().mean() / 255.0
        return torch.full(
            (self.channels, latent_t, latent_h, latent_w),
            float(mean_val),
            dtype=torch.float32,
        )


def test_action_time_offset_is_strictly_opt_in():
    """Without action_time_offset or observer, WorldActionModel is bit-identical to Motubrain 2.0."""
    cfg = ModelConfig(
        video_dim=4,
        action_dim=6,
        text_dim=8,
        width=32,
        heads=2,
        depth=2,
        ffn_dim=48,
        bridge_start=1,
        bridge_end=2,
        view_count=3,
        null_text_length=4,
        action_frequency_scale=0.125,
    )
    torch.manual_seed(0)
    model = WorldActionModel(cfg).eval()
    video = torch.randn(1, 6, 4)
    action = torch.randn(1, 8, 6)
    tv = torch.tensor([0.5])
    ta = torch.tensor([0.5])
    cond = {
        "video_positions": torch.tensor(
            [[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [4, 0, 0], [5, 0, 0]]]
        ),
        "view_ids": torch.zeros(1, 6, dtype=torch.long),
        "text": torch.zeros(1, 0, 8),
        "text_valid": torch.zeros(1, 0, dtype=torch.bool),
        "action_valid": torch.ones(1, 8, 6, dtype=torch.bool),
    }

    with torch.no_grad():
        v0, a0 = model(video, action, tv, ta, cond)
        v_zero, a_zero = model(
            video, action, tv, ta, {**cond, "action_time_offset": torch.tensor([0.0])}
        )
        v_shift, a_shift = model(
            video, action, tv, ta, {**cond, "action_time_offset": torch.tensor([4.0])}
        )

    torch.testing.assert_close(v0, v_zero)
    torch.testing.assert_close(a0, a_zero)
    # Directional V->A means video stream is unaffected by action RoPE offset, while action changes.
    torch.testing.assert_close(v0, v_shift)
    assert not torch.allclose(a0, a_shift)


@pytest.mark.parametrize(("ref_rgb", "expected_fc"), [(13, 4), (25, 7), (37, 10)])
def test_temporal_offset_packing_across_variable_context_lengths(ref_rgb, expected_fc):
    encoder = _StubVideoEncoder(channels=4)
    ref = torch.randint(0, 256, (ref_rgb, 3, 256, 464), dtype=torch.uint8)
    tgt = torch.randint(0, 256, (1, 3, 384, 464), dtype=torch.uint8)

    out = encode_entangle_videos(
        encoder,
        ref,
        tgt,
        target_latent_frames=4,
        observed_frames=1,
    )
    assert out["ref_latent_frames"] == expected_fc
    assert out["ref_spatial_tokens"] == 16 * 29
    assert out["ref_token_count"] == expected_fc * 16 * 29
    assert float(out["action_time_offset"]) == float(expected_fc)

    pos = out["video_positions"]
    ref_n = out["ref_token_count"]
    assert int(pos[:ref_n, 0].min()) == 0
    assert int(pos[:ref_n, 0].max()) == expected_fc - 1
    assert int(pos[ref_n:, 0].min()) == expected_fc
    assert int(pos[ref_n:, 0].max()) == expected_fc + 3
    assert int(pos[:ref_n, 1].min()) == int(pos[ref_n:, 1].min()) == 0
    assert int(pos[:ref_n, 2].min()) == int(pos[ref_n:, 2].min()) == 0

    obs = out["observed"]
    assert obs[:ref_n].all()
    assert obs[ref_n : ref_n + 24 * 29].all()
    assert not obs[ref_n + 24 * 29 :].any()

    views = out["view_ids"]
    assert (views[:ref_n] == 0).all()
    assert torch.equal(views[ref_n:], stitched_view_ids(4, 24, 29))
    assert set(views[ref_n:].tolist()) == {0, 1, 2}


def test_stitched_collage_and_top_letterbox_alignment():
    head = torch.full((1, 3, 720, 1280), 200, dtype=torch.uint8)
    left = torch.full((1, 3, 360, 640), 100, dtype=torch.uint8)
    right = torch.full((1, 3, 360, 640), 50, dtype=torch.uint8)
    stitched = stitch_target_frame(head, left, right)
    assert tuple(stitched.shape) == (1, 3, *STITCHED_RESOLUTION)

    parts = split_stitched_frame(stitched[0])
    assert len(parts) == 3
    assert parts[0].shape == (3, 256, 464)
    assert parts[1].shape == (3, 128, 232)
    assert parts[2].shape == (3, 128, 232)

    ref_raw = torch.full((13, 3, 720, 1280), 180, dtype=torch.uint8)
    ref_canvas = top_letterbox_reference(ref_raw)
    assert tuple(ref_canvas.shape) == (13, 3, 256, 464)


def test_reference_clock_and_nearest_timestamp_clamping():
    clock = ReferenceClock(window_frames=13, sample_hz=5.0, action_hz=10.0)
    assert clock.cursor_sec == 0.0
    assert clock.window_duration == pytest.approx(2.4)

    ts = sample_timestamps(clock.cursor_sec, num_frames=13, sample_hz=5.0)
    assert len(ts) == 13
    assert ts[0] == pytest.approx(0.0)
    assert ts[-1] == pytest.approx(2.4)

    idx = select_nearest_frame_indices(ts, source_fps=30.0, total_frames=61)
    assert idx[0] == 0
    assert idx[10] == 60
    assert idx[12] == 60

    assert clock.advance(10) == pytest.approx(1.0)
    assert clock.round_index == 1
    clock.reset()
    assert clock.cursor_sec == 0.0
    assert clock.round_index == 0


def test_adaptive_horizon_rule_and_attention_observer():
    cfg = AdaptiveHorizonConfig(
        mass_threshold=0.10,
        entropy_threshold=0.86,
        consecutive_steps=3,
        min_horizon=6,
        max_horizon=24,
    )
    mass = torch.full((24,), 0.25)
    entropy = torch.full((24,), 0.50)
    mass[10:14] = 0.05
    entropy[10:14] = 0.92
    assert compute_horizon(mass, entropy, cfg).horizon == 10

    mass2 = torch.full((24,), 0.02)
    entropy2 = torch.full((24,), 0.95)
    assert compute_horizon(mass2, entropy2, cfg).horizon == 6

    mass3 = torch.full((24,), 0.30)
    entropy3 = torch.full((24,), 0.40)
    mass3[8:10] = 0.01
    entropy3[8:10] = 0.99
    assert compute_horizon(mass3, entropy3, cfg).horizon == 24

    tracker = AdaptiveHorizon(ref_latent_frames=4, ref_spatial_tokens=2, config=cfg)
    q = torch.zeros(1, 2, 2, 4)
    k = torch.zeros(1, 2, 12, 4)
    q[:, :, 0, 0] = 20.0
    k[:, :, 0:2, 0] = 1.0
    q[:, :, 1, 1] = 20.0
    k[:, :, 8:12, 1] = 1.0
    tracker.observe(6, q, k, None)
    observed = tracker.finalize()
    assert observed.reference_mass[0] > 0.95
    assert observed.temporal_entropy[0] < 0.05
    assert observed.reference_mass[1] < 0.01
    assert observed.temporal_entropy[1] > 0.99


def test_distilled_four_step_sampler_nfe_and_ah_observer():
    cfg = ModelConfig(
        video_dim=4,
        action_dim=6,
        text_dim=8,
        width=32,
        heads=2,
        depth=2,
        ffn_dim=48,
        bridge_start=1,
        bridge_end=2,
        view_count=3,
        null_text_length=4,
    )
    model = WorldActionModel(cfg).eval()
    calls = []
    orig_forward = model.forward

    def counted(*args, **kwargs):
        calls.append((args[0].shape[1], "attention_observer" in kwargs))
        return orig_forward(*args, **kwargs)

    model.forward = counted

    positions = torch.tensor(
        [[[0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 0, 1], [2, 0, 0], [2, 0, 1], [3, 0, 0], [3, 0, 1]]]
    )
    batch = {
        "video": torch.randn(1, 8, 4),
        "video_positions": positions,
        "observed": torch.tensor([[True, True, True, True, True, True, False, False]]),
        "view_ids": torch.zeros(1, 8, dtype=torch.long),
        "text": torch.zeros(1, 0, 8),
        "text_valid": torch.zeros(1, 0, dtype=torch.bool),
        "action_valid": torch.ones(1, 8, 6, dtype=torch.bool),
        "action_time_offset": torch.tensor([2.0]),
    }

    gen = torch.Generator().manual_seed(0)
    v_cm, a_cm, h_cm = sample_entangle(
        model,
        batch,
        torch.randn(1, 8, 4, generator=gen),
        torch.randn(1, 8, 6, generator=gen),
        steps=4,
        sampler="consistency",
        video_shift=5.0,
        action_shift=1.0,
        ref_latent_frames=2,
        ref_spatial_tokens=2,
        generator=gen,
        adaptive_horizon=AdaptiveHorizonConfig(enabled=True, min_horizon=3, max_horizon=8),
    )
    assert len(calls) == 4
    assert [tok for tok, _ in calls] == [8, 8, 8, 8]
    assert [obs for _, obs in calls] == [False, False, True, False]
    assert h_cm is not None
    assert 3 <= h_cm.horizon <= 8
    assert torch.equal(v_cm[batch["observed"]], batch["video"][batch["observed"]])
    assert a_cm.isfinite().all()


def test_convert_supports_t_offset_distilled_bundle(tmp_path):
    cfg = ModelConfig(
        video_dim=4,
        action_dim=6,
        text_dim=8,
        width=128,
        heads=1,
        depth=2,
        ffn_dim=64,
        bridge_start=1,
        bridge_end=2,
        directional=True,
        view_count=3,
        null_text_length=4,
        video_rope=(32, 48, 48),
        action_rope=32,
        action_frequency_scale=0.125,
    )
    source = tmp_path / "src"
    source.mkdir()
    save_file(WorldActionModel(cfg).state_dict(), source / "weights.safetensors")
    (source / "config.yaml").write_text(
        "\n".join(
            [
                "model:",
                "  patch_size: 1",
                "  v_in_channels: 4",
                "  action_dim: 6",
                "  text_dim: 8",
                "  hidden_size: 128",
                "  num_attention_heads: 1",
                "  hidden_size_per_attention_head: 128",
                "  num_layers: 2",
                "  ffn_hidden_size: 64",
                "  action_mask_concat: true",
                "  rope_interpolate_factor: 8.0",
                "  bridge_layer_range: [1, 2]",
                "  v2a: true",
                "  multiview_rope_mode: t_offset",
                "  view_embed_mode: additive",
                "  view_embed_names: [cam_high, cam_left_wrist, cam_right_wrist]",
                "  caption_length: 4",
            ]
        )
        + "\n"
    )
    out_distill = tmp_path / "entangle-distill"
    convert(
        source,
        out_distill,
        sampler="consistency",
        steps=4,
        video_shift=5.0,
        action_shift=1.0,
    )
    assert entangle_sampling_options(out_distill) == {
        "sampler": "consistency",
        "steps": 4,
        "video_shift": 5.0,
        "action_shift": 1.0,
    }
    assert load_model(out_distill).config.view_count == 3


def test_tiny_entangle_distill_end_to_end(tmp_path):
    fixture = tmp_path / "tiny-entangle"
    create_tiny_entangle(fixture)
    record = json.loads((fixture / "observation.json").read_text())
    obs = read_entangle_observation(record, fixture, num_frames=5, sample_hz=5.0)

    distill_args = SimpleNamespace(
        model=fixture / "model",
        profile=fixture / "profile.json",
        embodiment=None,
        wan=str(fixture / "wan"),
        wan_subfolder=None,
        wan_config=None,
        text_encoder=None,
        caption_tensor=None,
        da3=None,
        da3_config=None,
        action_stats=None,
        encoder_device=None,
        encoder_offload=False,
        device="cpu",
        seed=0,
        bf16=False,
        mxfp8=False,
        compile=False,
        multistream="off",
        async_io=False,
        steps=None,
        video_shift=None,
        action_shift=None,
        adaptive_horizon=False,
    )
    policy = EntanglePolicy.from_options(distill_args)
    assert policy.processor.caption_features is not None
    assert policy.processor.caption_features["text"].shape == (1, 12)
    assert policy.sampling == {
        "sampler": "consistency",
        "steps": 4,
        "video_shift": 5.0,
        "action_shift": 1.0,
    }
    out = policy.predict(obs, auto_advance=True)
    assert out["action"].shape == out["decoded_action"].shape == (8, 6)
    assert out["decoded_valid"].all()
    assert int(out["execute_horizon"]) == 8
    assert policy.clock.cursor_sec == pytest.approx(0.8)

    out_file = tmp_path / "pred.safetensors"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "motubrain2.entangle",
            "--model",
            str(fixture / "model"),
            "--profile",
            str(fixture / "profile.json"),
            "--wan",
            str(fixture / "wan"),
            "--input",
            str(fixture / "observation.json"),
            "--adaptive-horizon",
            "--ah-min-horizon",
            "3",
            "--ah-max-horizon",
            "8",
            "--output",
            str(out_file),
        ],
        check=True,
    )
    saved = load_file(out_file)
    assert saved["decoded_action"].shape == (8, 6)
    assert saved["decoded_action"].isfinite().all()
    assert 3 <= int(saved["execute_horizon"]) <= 8
    assert saved["ah_reference_mass"].shape == (8,)
    assert saved["ah_temporal_entropy"].shape == (8,)
