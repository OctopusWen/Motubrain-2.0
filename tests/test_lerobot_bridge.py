import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from motubrain2.deployment.lerobot import run


class LeRobotBridgeTests(unittest.TestCase):
    def setUp(self):
        self.robot = MagicMock()
        self.robot.observation_features = {"cam": (8, 8, 3), "j0": float, "j1": float}
        self.robot.action_features = {"j0": float, "j1": float}
        self.robot.get_observation.return_value = {
            "cam": torch.zeros(8, 8, 3, dtype=torch.uint8),
            "j0": 6.0,
            "j1": 7.0,
        }
        self.policy = MagicMock()
        self.policy.processor = SimpleNamespace(
            observed_frames=1,
            sparse_history=None,
            views=[{"name": "top", "source": "head"}],
            actions=SimpleNamespace(wire_dim=2),
            action_steps=3,
        )
        self.policy.predict.return_value = {
            "decoded_action": torch.tensor(
                [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=torch.float64
            ),
            "decoded_valid": torch.ones(3, 2, dtype=torch.bool),
        }
        self.controller = {
            "camera_map": {"head": "cam"},
            "action_names": ["j1", "j0"],
            "state_names": ["j1", "j0"],
            "camera_extrinsic": torch.eye(4).tolist(),
        }

    def invoke(self, rounds=1):
        with patch("motubrain2.deployment.lerobot.time.sleep"):
            return run(
                self.robot,
                self.policy,
                self.controller,
                "fold",
                rounds=rounds,
                execute_prefix=2,
                fps=20.0,
            )

    def test_replans_and_transmits_only_the_selected_prefix_in_wire_order(self):
        self.assertEqual(self.invoke(rounds=2), 4)
        self.assertEqual(self.robot.get_observation.call_count, 2)
        obs = self.policy.predict.call_args.args[0]
        self.assertEqual(obs["instruction"], "fold")
        self.assertEqual(obs["state"].tolist(), [7.0, 6.0])
        self.assertEqual(obs["cameras"]["head"].shape, (1, 8, 8, 3))
        torch.testing.assert_close(obs["camera_extrinsic"], torch.eye(4))
        sent = [call.args[0] for call in self.robot.send_action.call_args_list]
        self.assertEqual(sent, [{"j1": 0.1, "j0": 0.2}, {"j1": 0.3, "j0": 0.4}] * 2)
        self.robot.__exit__.assert_called_once()

    def test_invalid_prefix_never_reaches_the_controller(self):
        for field, invalid in [
            ("decoded_action", float("nan")),
            ("decoded_valid", False),
        ]:
            with self.subTest(field=field):
                values = self.policy.predict.return_value[field]
                original = values[1, 1].item()
                values[1, 1] = invalid
                with self.assertRaisesRegex(ValueError, "invalid controller action"):
                    self.invoke()
                values[1, 1] = original
                self.robot.send_action.assert_not_called()
                self.robot.__exit__.assert_called()

    def test_refuses_unavailable_history_before_connecting(self):
        self.policy.processor.observed_frames = 2
        with self.assertRaisesRegex(ValueError, "one observed frame"):
            self.invoke()
        self.robot.__enter__.assert_not_called()
