import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from motubrain2.inference.action import ActionDecoder
from motubrain2.inference.sampling import sample, sampling_options
from motubrain2.inference.streams import InferenceStreams
from motubrain2.inference.transfers import download, upload
from motubrain2.model import ModelConfig, WorldActionModel


class ProfileAndTransfers(unittest.TestCase):
    def test_rotation_checks_follow_selected_output_order(self):
        profile = {
            "center": [0] * 5,
            "scale": [1, 2, 3, 4, 5],
            "output_indices": [1, 2, 3, 4, 0],
            "unit_quaternions": [[0, 1, 2, 3]],
        }
        decoder = ActionDecoder(profile, 5, "cpu")
        x = torch.tensor([[2, 0.5, 0, 0, 0]])
        mask = torch.ones_like(x, dtype=torch.bool)
        decoded, valid, bad = decoder.decode(x, mask)
        result = download({"action": decoded}, bad)
        torch.testing.assert_close(result["action"], torch.tensor([[1.0, 0, 0, 0, 2]]))
        self.assertTrue(valid.all())
        _, _, bad = decoder.decode(x * 2, mask)
        with self.assertRaisesRegex(ValueError, "group 0"):
            download({"action": decoded[:0]}, bad)

    def test_bundle_sampling_defaults_and_override(self):
        with TemporaryDirectory() as root:
            self.assertEqual(sampling_options(root)["steps"], 16)
            (Path(root) / "sampling.json").write_text(
                json.dumps(
                    {
                        "solver": "cm",
                        "steps": 2,
                        "video_shift": 3,
                        "action_shift": 2,
                    }
                )
            )
            opts = sampling_options(root)
            self.assertEqual(
                (opts["sampler"], opts["steps"], opts["video_shift"]),
                ("consistency", 2, 3),
            )
            self.assertEqual(sampling_options(root, "euler")["steps"], 16)
            self.assertEqual(sampling_options(root, steps=1)["steps"], 1)

    def test_async_upload_rejects_cpu(self):
        with self.assertRaisesRegex(ValueError, "CUDA"):
            upload({"value": torch.zeros(1)}, "cpu", asynchronous=True)


@unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA compute node")
class ModalityScheduling(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        cfg = ModelConfig(
            4, 6, 5, 32, 2, 2, 48, bridge_start=1, feature_layers=(0, 1), feature_dim=3
        )
        self.model = WorldActionModel(cfg).cuda().eval()
        self.data = {
            "video": torch.randn(3, 4),
            "video_positions": torch.tensor([[0, 0, 0], [1, 0, 0], [1, 0, 1]]),
            "action_valid": torch.ones(4, 6, dtype=torch.bool),
            "text": torch.randn(2, 5),
            "text_valid": torch.tensor([True, False]),
            "observed": torch.tensor([True, False, False]),
            "features": torch.randn(2, 3, 3),
            "features_valid": torch.tensor([True, True, False]),
        }

    @torch.inference_mode()
    def test_side_streams_match_sequential_on_nondefault_caller(self):
        device = torch.device("cuda", torch.cuda.current_device())
        caller = torch.cuda.Stream(device=device)
        caller.wait_stream(torch.cuda.current_stream(device))
        observed = {}

        def remember(name):
            def hook(*args):
                observed[name] = torch.cuda.current_stream(device).cuda_stream

            return hook

        streams = self.model.blocks[0].streams
        handles = [
            module.register_forward_hook(remember(name))
            for name, module in (
                ("vqkv", streams[0].qkv),
                ("aqkv", streams[1].qkv),
                ("vffn", streams[0].down),
                ("affn", streams[1].down),
            )
        ]
        try:
            with torch.cuda.stream(caller):
                batch = upload(self.data, device, asynchronous=True)
                v, a = (
                    torch.randn_like(batch["video"]),
                    torch.randn(1, 4, 6, device=device),
                )
                expected = sample(self.model, batch, v, a, steps=2)
                for mode in ("ffn", "all"):
                    with self.subTest(mode=mode):
                        got = sample(self.model, batch, v, a, steps=2, multistream=mode)
                        for a1, a2 in zip(expected, got):
                            torch.testing.assert_close(a1, a2, rtol=1e-5, atol=1e-5)
                        self.assertEqual(observed["vffn"], caller.cuda_stream)
                        self.assertNotEqual(observed["affn"], caller.cuda_stream)
                        self.assertEqual(observed["vqkv"], caller.cuda_stream)
                        self.assertEqual(
                            observed["aqkv"] == caller.cuda_stream, mode == "ffn"
                        )
                outputs = download(
                    {"video": got[0], "action": got[1]}, asynchronous=True
                )
                self.assertTrue(outputs["video"].is_pinned())
                self.assertTrue(torch.isfinite(outputs["action"]).all())
        finally:
            caller.synchronize()
            for handle in handles:
                handle.remove()

    @torch.inference_mode()
    def test_reuse_for_sequential_requests(self):
        device = torch.device("cuda", torch.cuda.current_device())
        runtime = InferenceStreams(self.model, device, "all")
        batch = upload(self.data, device)
        v, a = batch["video"], torch.zeros(1, 4, 6, device=device)
        with runtime.request(self.model, device):
            with self.assertRaisesRegex(RuntimeError, "active request"):
                sample(self.model, batch, v, a, steps=1, execution=runtime)
        for offset in (0, 2):
            inputs = (self.model, batch, v + offset, a + offset)
            expected = sample(*inputs, steps=2)
            actual = sample(*inputs, steps=2, execution=runtime)
            for x, y in zip(expected, actual):
                torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-5)
        with self.assertRaisesRegex(ValueError, "different model"):
            with runtime.request(WorldActionModel(self.model.config), device):
                self.fail("entered with a different model")

    def test_async_rotation_error_does_not_poison_next_request(self):
        decoder = ActionDecoder(
            {"center": [0] * 4, "scale": [1] * 4, "unit_quaternions": [[0, 1, 2, 3]]},
            4,
            "cuda",
        )
        mask = torch.ones(1, 4, dtype=torch.bool, device="cuda")
        x = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device="cuda")
        for factor in (2, 1):
            decoded, _, errors = decoder.decode(factor * x, mask)
            if factor == 2:
                with self.assertRaisesRegex(ValueError, "group 0"):
                    download({"action": decoded[:0]}, errors, asynchronous=True)
            else:
                host = download({"action": decoded}, errors, asynchronous=True)
                torch.testing.assert_close(host["action"], x.cpu())

    @torch.inference_mode()
    def test_error_drains_then_accepts_another_request(self):
        model = self.model
        batch = upload(self.data, "cuda", asynchronous=True)
        args = (model, batch, batch["video"], torch.zeros(1, 4, 6, device="cuda"))

        def fail(*args):
            raise RuntimeError("injected side stage failure")

        hook = model.blocks[0].streams[1].up.register_forward_hook(fail)
        try:
            with self.assertRaisesRegex(RuntimeError, "injected"):
                sample(*args, steps=1, multistream="all")
        finally:
            hook.remove()
        _, actions = sample(*args, steps=1, multistream="all")
        self.assertTrue(torch.isfinite(actions).all())
        with self.assertRaisesRegex(ValueError, "gradients disabled"):
            InferenceStreams(model.train(), args[2].device, "all")
