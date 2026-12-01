import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image

from motubrain2.data.history import SparseHistory
from motubrain2.inference.policy import RawPolicy
from motubrain2.data.raw import read_observation


class HistoryTests(unittest.TestCase):
    def test_indices_follow_episode_anchor_and_published_strides(self):
        self.assertEqual(SparseHistory("causal_5_to_2", 3).indices(10), [0, 0, 1, 4, 7])
        self.assertEqual(
            SparseHistory("causal_9_to_3", 16).indices(160),
            [0, 32, 48, 64, 80, 96, 112, 128, 144],
        )
        self.assertEqual(SparseHistory("causal_9_to_3", 16).indices(0), [0] * 9)

    def test_indexed_images_select_history_and_current_without_future_leakage(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            images = [f"{i}.png" for i in range(15)]
            for i, name in enumerate(images):
                Image.new("RGB", (2, 1), (i, 0, 0)).save(root / name)
            record = {"cameras": {"head": {"images": images, "indices": [10, 14]}}}
            observation = read_observation(
                record, root, SparseHistory("causal_5_to_2", 3)
            )
            self.assertEqual(
                observation["history_cameras"]["head"][:, 0, 0, 0].tolist(),
                [0, 0, 1, 4, 7],
            )
            self.assertEqual(
                observation["cameras"]["head"][:, 0, 0, 0].tolist(), [10, 14]
            )

    def test_policy_returns_current_and_future_for_each_view(self):
        sample = {
            "video": torch.arange(8.0).view(8, 1),
            "video_positions": torch.tensor(
                [[t, 0, 0] for _ in range(2) for t in range(4)]
            ),
            "action_valid": torch.ones(2, 1, dtype=torch.bool),
        }
        processor = SimpleNamespace(
            sparse_history=SparseHistory("causal_5_to_2", 3),
            encode=lambda obs: sample,
            actions=SimpleNamespace(decode=lambda action, valid: (action, valid)),
            pose=lambda obs: {},
        )
        policy = RawPolicy(None, processor, "cpu", {})
        with patch(
            "motubrain2.inference.policy.sample",
            return_value=(sample["video"][None], torch.zeros(1, 2, 1)),
        ) as denoise:
            predicted = policy.predict({})
        self.assertEqual(predicted["video"].flatten().tolist(), [2, 3, 6, 7])
        self.assertEqual(
            denoise.call_args.args[2][0, [0, 1, 4, 5]].count_nonzero().item(), 0
        )

    def test_seed_draws_one_channel_first_latent_per_camera_then_controller_channels(
        self,
    ):
        record = {
            "video": torch.zeros(5, 3),
            "view_ids": torch.tensor([2, 2, 7, 7, 7]),
            "action_valid": torch.ones(4, 2, dtype=torch.bool),
        }
        processor = SimpleNamespace(
            sparse_history=None,
            encode=lambda obs: record,
            pose=lambda obs: {},
            actions=SimpleNamespace(decode=lambda action, valid: (action, valid)),
        )
        policy = RawPolicy(None, processor, "cpu", {}, seed=42)
        generator = torch.Generator().manual_seed(42)
        expected_video = torch.cat(
            [torch.randn(3, n, generator=generator).T for n in (2, 3)]
        )
        expected_action = torch.randn(2, 4, generator=generator).T
        with patch(
            "motubrain2.inference.policy.sample",
            return_value=(record["video"][None], expected_action[None]),
        ) as denoise:
            policy.predict({})
        torch.testing.assert_close(
            denoise.call_args.args[2][0], expected_video, rtol=0, atol=0
        )
        torch.testing.assert_close(
            denoise.call_args.args[3][0], expected_action, rtol=0, atol=0
        )
