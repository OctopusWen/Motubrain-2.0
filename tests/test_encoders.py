import unittest
from types import SimpleNamespace

import numpy as np
import torch

from motubrain2.model.encoders import T5GemmaTextEncoder, WanVideoEncoder


class TinyVAE(torch.nn.Module):
    config = SimpleNamespace(
        scale_factor_spatial=1,
        scale_factor_temporal=4,
        latents_mean=[0.0, 0.0, 0.0],
        latents_std=[1.0, 1.0, 1.0],
    )

    def encode(self, pixels):
        # Include the clip length so separately encoded histories are distinguishable.
        value = pixels[:, :, ::4] + pixels.shape[2] - 1
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: value))


class TinyText(torch.nn.Module):
    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1))


class EncoderTests(unittest.TestCase):
    def setUp(self):
        self.video = WanVideoEncoder(TinyVAE(), device="cpu", dtype=torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_offload_restores_pinned_weights_after_forward_error_and_retry(self):
        from motubrain2.model.offload import with_cpu_weights

        layer = torch.nn.Linear(2, 2).requires_grad_(False)
        layer.register_buffer("scale", torch.ones(1))

        def run(fail):
            self.assertTrue(layer.weight.is_cuda and layer.scale.is_cuda)
            if fail:
                raise RuntimeError("forward failed")
            return layer.weight.sum().cpu()

        forward = with_cpu_weights(run, "cuda", layer)
        host_weight, host_scale = layer.weight, layer.scale
        self.assertTrue(host_weight.is_pinned() and host_scale.is_pinned())
        with self.assertRaisesRegex(RuntimeError, "forward failed"):
            forward(True)
        self.assertIs(layer.weight, host_weight)
        self.assertIs(layer.scale, host_scale)
        torch.testing.assert_close(forward(False), host_weight.sum())
        self.assertIs(layer.weight, host_weight)
        self.assertIs(layer.scale, host_scale)

    def test_wan_normalizes_all_uint8_levels_before_bf16_rounding(self):
        class IdentityVAE(TinyVAE):
            def encode(self, pixels):
                return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: pixels))

        levels = np.arange(256, dtype=np.uint8)
        rgb = torch.from_numpy(levels).reshape(1, 1, 16, 16).expand(1, 3, 16, 16)
        normalized = levels.astype(np.float32) / np.float32(255)
        expected = torch.from_numpy(normalized * 2 - 1).bfloat16().float()
        devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        for device in devices:
            with self.subTest(device=device):
                encoder = WanVideoEncoder(
                    IdentityVAE(), device=device, dtype=torch.bfloat16
                )
                actual = encoder._encode_clip(rgb)[0].flatten()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_sparse_memory_is_encoded_independently_and_pinned_across_views(self):
        for length in (5, 9):
            with self.subTest(history_frames=length):
                past = torch.arange(length, dtype=torch.uint8)[
                    :, None, None, None
                ].expand(-1, 3, 1, 1)
                clip = torch.full((1, 3, 1, 1), 30, dtype=torch.uint8)
                result = self.video.encode_views(
                    [clip, clip], history_clips=[past, past], latent_frames=2
                )
                memory = self.video.encode_views(
                    [past],
                    latent_frames=(length - 1) // 4 + 1,
                    observed_frames=(length - 1) // 4 + 1,
                )["video"]
                current_only = self.video.encode_views([clip], latent_frames=2)[
                    "video"
                ][0]
                for camera in (0, 1):
                    view = result["view_ids"] == camera
                    tokens = result["video"][view]
                    torch.testing.assert_close(tokens[: len(memory)], memory)
                    torch.testing.assert_close(tokens[len(memory)], current_only)
                    self.assertEqual(
                        result["observed"][view].tolist(),
                        [True] * (len(memory) + 1) + [False],
                    )
                    self.assertEqual(
                        result["video_positions"][view, 0].tolist(),
                        list(range(len(memory) + 2)),
                    )

    def test_camera_patches_view_positions_and_future_slots(self):
        rgb = torch.arange(12, dtype=torch.uint8).view(1, 3, 2, 2)
        tokens = self.video.encode_views(
            [rgb, rgb.expand(1, 3, 2, 2).repeat(1, 1, 2, 1)],
            latent_frames=2,
            view_ids=[2, 0],
            patch_size=2,
            rope_mode="hw_offset",
        )
        self.assertEqual(
            tokens["video_positions"].tolist(),
            [
                [0, 0, 0],
                [1, 0, 0],
                [0, 1, 1],
                [0, 2, 1],
                [1, 1, 1],
                [1, 2, 1],
            ],
        )
        self.assertEqual(tokens["view_ids"].tolist(), [2, 2, 0, 0, 0, 0])
        self.assertEqual(
            tokens["observed"].tolist(), [True, False, True, True, False, False]
        )
        expected = rgb[0].permute(1, 2, 0).reshape(-1).float() * (2 / 255) - 1
        torch.testing.assert_close(tokens["video"][0], expected)
        self.assertFalse(tokens["video"][~tokens["observed"]].any())

    def test_multiframe_observation_leaves_future_slots_empty(self):
        rgb = torch.zeros((5, 3, 2, 2), dtype=torch.uint8)
        prefix = self.video.encode_views([rgb], latent_frames=3, observed_frames=2)
        observed = self.video.encode_views([rgb], latent_frames=2, observed_frames=2)
        torch.testing.assert_close(prefix["video"][prefix["observed"]], observed["video"])
        self.assertFalse(prefix["video"][~prefix["observed"]].any())
        with self.assertRaisesRegex(ValueError, "RGB frames"):
            self.video.encode_views([rgb], latent_frames=2, observed_frames=1)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
    def test_text_precision_restores_tf32_after_encoder_error(self):
        def tokenize(*args, **kwargs):
            ids = torch.ones((1, 1), dtype=torch.long)
            return {"input_ids": ids, "attention_mask": ids}

        test = self

        class FailingEncoder(torch.nn.Module):
            def forward(self, **kwargs):
                test.assertFalse(torch.backends.cuda.matmul.allow_tf32)
                test.assertTrue(torch.is_autocast_enabled("cuda"))
                test.assertEqual(torch.get_autocast_dtype("cuda"), torch.float32)
                raise RuntimeError("encoder error")

        previous = torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            encoder = T5GemmaTextEncoder(tokenize, FailingEncoder(), device="cuda")
            with self.assertRaisesRegex(RuntimeError, "encoder error"):
                encoder.encode("fold")
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous

    def test_text_preserves_unpadded_encoder_states(self):
        def tokenize(prompt, *, return_tensors, truncation, max_length):
            self.assertEqual(
                (prompt, return_tensors, truncation, max_length),
                ("fold", "pt", True, 4096),
            )
            return {
                "input_ids": torch.tensor([[3, 5, 0]]),
                "attention_mask": torch.tensor([[1, 1, 0]]),
            }

        encoder = T5GemmaTextEncoder(tokenize, TinyText(), device="cpu")
        encoded = encoder.encode("fold")
        self.assertEqual(encoded["text"].tolist(), [[3], [5]])
        self.assertEqual(encoded["text_valid"].tolist(), [True, True])
