import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from motubrain2.inference.policy import RawPolicy
from motubrain2.inference.rtc import TrainRTC
from motubrain2.data.robot import RobotActionProfile


class RawRTCTests(unittest.TestCase):
    def test_constraint_uses_controller_fp32_at_the_wire_boundary(self):
        eef = {"name": "arm", "kind": "eef_camera", "model_offset": 0}
        profile = RobotActionProfile(
            {
                "fields": [eef],
                "normalization": {
                    "center": [1e-9, 0, 0, 0, 0, 0, 0, 0, 0],
                    "scale": [0.002] * 9,
                },
            },
            9,
        )
        anchor = [1.0, 0, 0, 0, 0, 0, 1]
        future = [[1.00000001, 0, 0, 0, 0, 0, 1]]
        encoded, _ = profile.encode_constraint(
            future, state=anchor, camera_extrinsic=torch.eye(4)
        )
        self.assertEqual(encoded.dtype, torch.float32)
        self.assertEqual(encoded[0, 0].item(), (torch.tensor(-1e-9) / 0.002).item())

    def test_rtc_fills_model_only_slots_from_calibration(self):
        spec = {
            "fields": [{"name": "gripper", "kind": "linear", "width": 1, "model_offset": 0}],
            "prediction_only_indices": [1, 2],
            "absolute_prediction_only_indices": [2],
            "normalization": {"file": "bounds.json", "embodiment": "arm"},
        }
        bounds = {"arm": {"action_norm": {
            "global": {"q99": {"action_min": [0, 0, 1], "action_max": [2, 2, 3]}},
            "stepwise": {"q99": {"action_min": [[0, 3, 0], [0, 5, 0]],
                                  "action_max": [[2, 5, 2], [2, 7, 2]]}},
        }}}
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "bounds.json").write_text(json.dumps(bounds))
            profile = RobotActionProfile(spec, 3, base_dir=directory)
        actions = [[1.5], [1.5]]
        encoded, mask = profile.encode_constraint(actions)
        self.assertTrue(mask.all())
        self.assertTrue(torch.equal(encoded, torch.tensor([[0.5, -4, -2], [0.5, -6, -2]])))

    def test_gripper_wire_units_and_saturation(self):
        field = {"name": "gripper", "kind": "linear", "width": 1, "model_offset": 0,
                 "wire_scale": 1000, "wire_clip": [0, 70]}
        profile = RobotActionProfile({"fields": [field]}, 1)
        commands = [[-1], [35], [75]]
        expected = torch.tensor([[0.0], [0.035], [0.070]])
        self.assertTrue(torch.equal(profile.encode_constraint(commands)[0], expected))
        decoded, valid = profile.decode(torch.tensor([[-0.1], [0.035], [0.2]]),
                                        profile.valid_mask(3))
        self.assertTrue(torch.equal(decoded, torch.tensor([[0.0], [35.0], [70.0]])))
        self.assertTrue(valid.all())

    def test_pose_decoder_at_mixed_sign_half_turn(self):
        profile = RobotActionProfile(
            {"fields": [{"name": "arm", "kind": "eef_absolute", "model_offset": 0}]}, 9
        )
        rotation = [[0, 0, 0, 0, -1, 0, -1, 0, 0]]
        pose, _ = profile.decode(rotation, profile.valid_mask(1))
        self.assertLess((pose[:, 3] * pose[:, 4]).item(), 0)
        packed, _ = profile.encode_constraint(pose)
        torch.testing.assert_close(packed, torch.tensor(rotation, dtype=packed.dtype))

    def test_anchor_scopes_actions_and_preserves_vision_state(self):
        profile = RobotActionProfile(
            {
                "fields": [
                    {"name": "arm", "kind": "relative", "width": 1, "model_offset": 0},
                    {"name": "head", "kind": "relative", "width": 1, "model_offset": 1,
                     "model_used": False},
                ]
            },
            2,
        )
        record = {"video": torch.ones(1, 1), "action_valid": profile.valid_mask(2)}
        processor = SimpleNamespace(
            sparse_history=None, encode=Mock(return_value=record), actions=profile
        )
        policy = RawPolicy(None, processor, "cpu", {})
        obs = {"state": [1, 2], "camera_extrinsic": torch.eye(4)}
        rtc = TrainRTC(anchor=[10, 20], future=[[11, 21], [12, 22], [13, 23]], delay=9)

        def sample(model, batch, video, action, *, action_prefix, **kwargs):
            self.assertEqual(action_prefix.dtype, torch.float32)
            torch.testing.assert_close(action_prefix, torch.tensor([[[1., 0.], [2., 0.]]]))
            return video, action_prefix

        with patch("motubrain2.inference.policy.sample", side_effect=sample):
            outputs = policy.predict(obs, rtc=rtc)
        processor.encode.assert_called_once_with(obs)
        self.assertEqual(obs["state"], [1, 2])
        torch.testing.assert_close(
            outputs["decoded_action"], torch.tensor([[11., 20.], [12., 20.]])
        )
        self.assertTrue(outputs["decoded_valid"].all())

    def test_request_seed_advances_on_success_and_resets(self):
        profile = RobotActionProfile(
            {"fields": [{"name": "arm", "kind": "linear", "width": 1, "model_offset": 0}]},
            1,
        )
        processor = SimpleNamespace(
            sparse_history=None,
            encode=lambda obs: {"video": torch.ones(1, 1), "action_valid": profile.valid_mask(1)},
            pose=lambda obs: {},
            actions=profile,
        )
        policy = RawPolicy(None, processor, "cpu", {}, seed=42, increment_seed=True)
        seeds = []

        def sample(model, batch, video, action, *, generator, **kwargs):
            seeds.append(generator.initial_seed())
            if len(seeds) == 2:
                raise RuntimeError("test failed request")
            return video, action

        with patch("motubrain2.inference.policy.sample", side_effect=sample):
            policy.predict({})
            with self.assertRaisesRegex(RuntimeError, "test failed request"):
                policy.predict({})
            policy.predict({})
            policy.reset()
            policy.predict({})
        self.assertEqual(seeds, [42, 43, 43, 42])
