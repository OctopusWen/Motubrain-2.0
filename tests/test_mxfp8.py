import json

import pytest
import torch
from torch import nn

from motubrain2.inference.mxfp8 import (
    MXFP8Linear,
    VIDEO_LINEARS,
    quantize,
    quantize_video_layers,
)
from motubrain2.inference.mxfp8_overlay import export_overlay, load_overlay
from motubrain2.checkpoints.io import load_model, save_bundle
from motubrain2.model import ModelConfig, WorldActionModel


def _unswizzle(scales, rows, groups):
    """Read hardware tile offsets independently of the packing implementation."""
    result = torch.empty((rows, groups), dtype=torch.float32)
    tiles_per_row = (groups + 3) // 4
    raw = scales.view(torch.uint8)
    for row in range(rows):
        for group in range(groups):
            tile = 512 * ((row // 128) * tiles_per_row + group // 4)
            offset = tile + (row % 32) * 16 + ((row % 128) // 32) * 4 + group % 4
            result[row, group] = torch.exp2(raw[offset].float() - 127)
    return result


def test_mxfp8_scales_follow_32_element_k_blocks_and_blackwell_layout():
    x = torch.zeros(129, 128)
    x[0, :32] = 1
    x[0, 32:64] = 16
    x[128, 96:] = -64
    q, scales = quantize(x)
    decoded = q.float().reshape(129, 4, 32) * _unswizzle(scales, 129, 4)[..., None]
    torch.testing.assert_close(decoded.reshape_as(x), x, rtol=0, atol=0)
    assert q.dtype == torch.float8_e4m3fn
    assert scales.dtype == torch.float8_e8m0fnu
    assert scales.numel() == 2 * 128 * 4


def test_mxfp8_random_values_have_bounded_reconstruction_error():
    x = torch.randn(7, 256) * 3
    q, scales = quantize(x)
    decoded = q.float().reshape(7, 8, 32) * _unswizzle(scales, 7, 8)[..., None]
    assert (decoded.reshape_as(x) - x).abs().max() < 0.5


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 10,
    reason="CUTLASS MXFP8 requires a Blackwell GPU",
)
def test_cutlass_mxfp8_linear_matches_bf16_on_gpu():
    pytest.importorskip("flashinfer")
    torch.manual_seed(1)
    source = nn.Linear(128, 256, bias=False, device="cuda", dtype=torch.bfloat16).eval()
    value = torch.randn(129, 128, device="cuda", dtype=torch.bfloat16)
    quantized = MXFP8Linear(source)
    with torch.inference_mode():
        actual = quantized(value)
        expected = source(value)
    torch.testing.assert_close(actual, expected, atol=0.12, rtol=0.12)


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] < 10,
    reason="CUTLASS MXFP8 requires a Blackwell GPU",
)
def test_video_overlay_round_trip_and_checkpoint_validation(tmp_path):
    config = ModelConfig(8, 6, 8, 128, 2, 1, 128)
    source = WorldActionModel(config).eval()
    bundle, overlay = tmp_path / "bundle", tmp_path / "overlay"
    save_bundle(config, source.state_dict(), bundle)
    export_overlay(bundle, overlay)
    direct = load_model(bundle).eval().to("cuda", torch.bfloat16)
    restored = load_model(bundle).eval().to("cuda", torch.bfloat16)
    quantize_video_layers(direct)
    load_overlay(bundle, overlay, restored, "cuda")
    for name in VIDEO_LINEARS:
        expected = getattr(direct.blocks[0].streams[0], name)
        actual = getattr(restored.blocks[0].streams[0], name)
        assert torch.equal(
            actual.qweight.view(torch.uint8), expected.qweight.view(torch.uint8)
        )
        assert torch.equal(actual.scale.view(torch.uint8), expected.scale.view(torch.uint8))
    manifest = overlay / "manifest.json"
    metadata = json.loads(manifest.read_text())
    metadata["base_sha256"] = "0" * 64
    manifest.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="another checkpoint"):
        load_overlay(
            bundle,
            overlay,
            load_model(bundle).eval().to("cuda", torch.bfloat16),
            "cuda",
        )
