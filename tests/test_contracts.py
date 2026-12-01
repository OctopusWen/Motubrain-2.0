"""Run the tensor checks on a compute node with PyTorch installed."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from motubrain2.inference.sampling import sample
from motubrain2.model import ModelConfig, WorldActionModel
from motubrain2.model.operators import use_triton_rms
from motubrain2.model.transformer import rotary_angles, rotary_table, rotate


class Contracts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = WorldActionModel(ModelConfig(4, 3, 5, 32, 2, 2, 32)).eval()
        self.batch = {
            "video": torch.randn(2, 4, 4),
            "video_positions": torch.randint(4, (2, 4, 3)),
            "text": torch.randn(2, 2, 5),
            "text_valid": torch.tensor([[True, False]] * 2),
            "action": torch.randn(2, 3, 3),
            "action_valid": torch.tensor([[[True, True, False]] * 3] * 2),
            "observed": torch.tensor([[True, False, False, False]] * 2),
        }

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_bf16_policy_keeps_normalized_inputs_and_velocities_in_fp32(self):
        model = self.model.to(device="cuda", dtype=torch.bfloat16).eval()
        batch = {k: v.cuda() for k, v in self.batch.items()}
        t = torch.ones(2, device="cuda")
        normalized = []

        def capture(module, args, output):
            normalized.append(output.dtype)

        with model.video_input.register_forward_hook(capture), torch.inference_mode():
            video, action = model(batch["video"], batch["action"], t, t, batch)
        self.assertEqual(normalized, [torch.float32])
        self.assertEqual((video.dtype, action.dtype), (torch.float32, torch.float32))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_rtc_bf16_predictions_match_under_caller_autocast(self):
        model = self.model.to(device="cuda", dtype=torch.bfloat16)
        batch = {k: v.cuda() for k, v in self.batch.items()}
        tv = torch.ones(2, device="cuda")
        ta = torch.ones((2, 3), device="cuda")
        ta[:, 0] = 0
        args = (batch["video"], batch["action"], tv, ta, batch)
        with torch.inference_mode():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                expected = model(*args)
            observed = model(*args)
        for actual, reference in zip(observed, expected, strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_packed_rms_rounds_activations_before_applying_affine_weight(self):
        norm = self.model.video_input[1].to(device="cuda", dtype=torch.bfloat16)
        x = torch.arange(1, 33, device="cuda").bfloat16().expand(3, 32)
        if not use_triton_rms(x):
            self.skipTest("Triton is required")
        with torch.no_grad(), patch(
            "motubrain2.model.operators._apex_rmsnorm", return_value=None
        ):
            norm.weight.fill_(1.3)
            actual = norm.eval()(x, packed=True)
            inverse = (x.float().square().mean(-1, keepdim=True) + norm.eps).rsqrt()
            expected = (x.float() * inverse).bfloat16() * norm.weight
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    @torch.inference_mode()
    def test_rotary_rms_forward(self):
        x = torch.randn(
            2, 7, 3, 24, device="cuda", dtype=torch.bfloat16
        )
        if not use_triton_rms(x):
            self.skipTest("Triton is required")
        from motubrain2.model._rms import scaled_rms_forward

        weight = torch.randn(24, device=x.device, dtype=x.dtype)
        positions = torch.randint(5, (2, 7, 3), device=x.device)
        angles = rotary_angles(positions, (4, 8, 6), 256.0)
        actual = scaled_rms_forward(x, weight, 0, *rotary_table(angles, x.size(-1)))
        normalized = torch.nn.functional.rms_norm(
            x.float(), (24,), weight.float(), 1e-6
        )
        expected = (
            rotate(normalized.transpose(1, 2), angles).transpose(1, 2).to(x.dtype)
        )
        torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)

    def test_gate_normalizes_both_residual_branches(self):
        stream = self.model.blocks[0].streams[0]
        x, projected = torch.randn(2, 4, 32), torch.randn(2, 4, 32) * 20
        gates = [torch.randn(2, 1, 32) for _ in range(3)]

        def rms(v):
            return v * (v.square().mean(-1, keepdim=True) + 1e-6).rsqrt()

        expected = x + gates[0].tanh() * rms(projected)
        left, right = stream.up(rms(expected) * (1 + gates[1])).chunk(2, -1)
        expected = expected + gates[2].tanh() * rms(
            stream.down(torch.nn.functional.silu(left) * right)
        )
        actual = stream.update(x, projected, gates)
        torch.testing.assert_close(actual, expected)

    def test_direction_and_padding(self):
        b = self.batch
        t = torch.ones(2)
        v, a = self.model(b["video"], b["action"], t, t, b)
        other_v, _ = self.model(b["video"], b["action"] + 10, t, t, b)
        torch.testing.assert_close(v, other_v)
        b["text"][:, 1] += 100
        v2, a2 = self.model(b["video"], b["action"], t, t, b)
        torch.testing.assert_close(v, v2)
        torch.testing.assert_close(a, a2)

    @torch.inference_mode()
    def test_rtc_projects_only_valid_context_rows(self):
        model = WorldActionModel(
            replace(self.model.config, feature_dim=8, feature_layers=(0,))
        ).eval()
        valid = torch.tensor([[True, False, False], [True, True, True]])
        feature_valid = torch.tensor([[True, True, True], [True, True, False]])
        b = dict(
            self.batch,
            text=torch.randn(2, 3, 5),
            text_valid=valid,
            features=torch.randn(2, 1, 3, 8),
            features_valid=feature_valid,
        )
        shapes = {}

        def record(name):
            def hook(module, inputs):
                shapes[name] = inputs[0].shape

            return hook

        text = model.blocks[0].streams[2]
        geometry = model.blocks[0].features
        handles = [
            module.register_forward_pre_hook(record(name))
            for name, module in (
                ("qkv", text.qkv),
                ("ffn", text.up),
                ("features", geometry.input),
            )
        ]
        t = torch.ones(2)
        action_time = torch.tensor([[0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
        try:
            first = model(b["video"], b["action"], t, action_time, b)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(shapes, {"qkv": (4, 32), "ffn": (4, 32), "features": (5, 8)})
        b["text"][~valid] = 160
        b["features"][:, 0][~feature_valid] = -100
        second = model(b["video"], b["action"], t, action_time, b)
        for expected, actual in zip(first, second, strict=True):
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    def test_pinned_outputs(self):
        b = self.batch
        video, action = sample(
            self.model,
            b,
            torch.randn_like(b["video"]),
            torch.randn_like(b["action"]),
            steps=2,
        )
        torch.testing.assert_close(video[b["observed"]], b["video"][b["observed"]])
        self.assertTrue((action[~b["action_valid"]] == 0).all())

    def test_auxiliary_features_only_condition_actions(self):
        model = WorldActionModel(
            replace(
                self.model.config,
                feature_dim=8,
                feature_layers=(0, 1),
                view_count=2,
                null_text_length=2,
                bridge_start=1,
            )
        ).eval()
        b = dict(self.batch)
        b.update(
            features=torch.randn(2, 2, 3, 8),
            features_valid=torch.tensor([[True, True, False]] * 2),
            view_ids=torch.tensor([[0, 1, 0, 1]] * 2),
            text=b["text"][:, :0],
        )
        t = torch.full((2,), 0.5)
        v1, a1 = model(b["video"], b["action"], t, t, b)
        b["features"][:, :, -1] += 100
        _, masked = model(b["video"], b["action"], t, t, b)
        torch.testing.assert_close(a1, masked)
        b["features"][:, :, 0] += 10
        v2, a2 = model(b["video"], b["action"], t, t, b)
        torch.testing.assert_close(v1, v2)
        self.assertFalse(torch.allclose(a1, a2))


if __name__ == "__main__":
    unittest.main()
