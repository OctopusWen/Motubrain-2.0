import json
import unittest
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pipe
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from motubrain2.deployment.policy_worker import ProcessPolicy, serve


class PolicyWorkerTests(unittest.TestCase):
    def test_persistent_predictions_and_numeric_tensor_transport(self):
        policy = Mock()
        policy.processor = SimpleNamespace(
            profile={},
            observed_frames=1,
            views=[{"name": "front"}],
            action_steps=2,
            actions=SimpleNamespace(wire_dim=2),
        )
        actions = torch.tensor([[0.5, 0.1], [0.2, 0.4]])
        valid = torch.ones_like(actions, dtype=torch.bool)
        policy.predict.side_effect = [
            {"decoded_action": a, "decoded_valid": valid} for a in (actions, -actions)
        ]
        make = Mock(return_value=policy)
        camera = torch.full((1, 4, 5, 3), 27, dtype=torch.uint8)
        with ThreadPoolExecutor(max_workers=1) as pool:
            parent, child = Pipe()
            with parent, child:
                worker = pool.submit(serve, child, make)
                parent.send_bytes(b"{}")
                remote = ProcessPolicy(parent, json.loads(parent.recv_bytes()))
                self.assertEqual(remote.processor.actions.wire_dim, 2)
                self.assertIsNone(remote.processor.sparse_history)
                for prompt, expected in [("抓起", actions), ("put down", -actions)]:
                    got = remote.predict(
                        {
                            "instruction": prompt,
                            "cameras": {"front": camera, "center": camera},
                            "state": torch.tensor([1.0, 2.0]),
                            "camera_extrinsic": torch.eye(4),
                        }
                    )
                    torch.testing.assert_close(got["decoded_action"], expected)
                    torch.testing.assert_close(got["decoded_valid"], valid)
                    received = policy.predict.call_args.args[0]
                    self.assertEqual(received["instruction"], prompt)
                    torch.testing.assert_close(received["cameras"]["front"], camera)
                    torch.testing.assert_close(received["cameras"]["center"], camera)
                    torch.testing.assert_close(
                        received["state"], torch.tensor([1.0, 2.0])
                    )
                    torch.testing.assert_close(
                        received["camera_extrinsic"], torch.eye(4)
                    )
                parent.close()
                worker.result(timeout=10)
            make.assert_called_once()
