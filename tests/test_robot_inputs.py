import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import torch
from torch import nn

from motubrain2.model.geometry import DA3Encoder
from motubrain2.data.robot import RobotActionProfile, prepare_views


class RobotInputTests(unittest.TestCase):
    def test_camera_relative_pose(self):
        profile = RobotActionProfile(
            {
                "fields": [
                    {"name": "eef", "kind": "eef_camera", "model_offset": 3},
                    {"name": "grip", "kind": "linear", "model_offset": 1, "width": 1},
                ]
            },
            12,
        )
        # A base-Y wrist rotation around an initially tilted wrist becomes camera-X.
        root_half = 2**-0.5
        state = torch.tensor([1, 1, 1, root_half, 0, 0, root_half, 0.2])
        goal = torch.tensor([[1.0, 3.0, 1.0, 0.5, 0.5, -0.5, 0.5, 0.7]])
        camera = torch.tensor([[0, -1, 0, 5], [1, 0, 0, 4], [0, 0, 1, 3], [0, 0, 0, 1]])
        model, mask = profile.encode_constraint(goal, state=state, camera_extrinsic=camera)
        torch.testing.assert_close(
            model[0, 3:], torch.tensor([2.0, 0, 0, 1, 0, 0, 0, 0, 1])
        )
        self.assertEqual(model[0, 1], goal[0, -1])
        self.assertTrue(torch.equal(mask, profile.valid_mask(1)))
        wire, valid = profile.decode(model, mask, state=state, camera_extrinsic=camera)
        torch.testing.assert_close(wire, goal)
        self.assertTrue(valid.all())

        # An absent pose may contain padding, even when no reference state is supplied.
        model[:, 3:] = float("nan")
        mask[:, 3:] = False
        decoded, valid = profile.decode(model, mask)
        self.assertTrue(decoded.isfinite().all())
        self.assertEqual(valid.sum(), 1)
        mask[0, 3] = True
        model[0, 3] = 1
        with self.assertRaisesRegex(ValueError, "share validity"):
            profile.decode(model, mask)

    def test_global_grippers_and_stepwise_joints(self):
        with TemporaryDirectory() as folder:
            stats = {
                "global": {"q99": {"action_min": [10, 0, 3], "action_max": [30, 0, 3]}},
                "stepwise": {
                    "q99": {
                        "action_min": [[0, -2, 0], [0, -4, 0]],
                        "action_max": [[0, 2, 0], [0, 4, 0]],
                    }
                },
            }
            Path(folder, "stats.json").write_text(
                json.dumps({"robot": {"action_norm": stats}})
            )
            profile = RobotActionProfile(
                {
                    "fields": [
                        {
                            "name": "grip",
                            "kind": "linear",
                            "width": 1,
                            "model_offset": 0,
                        },
                        {
                            "name": "joint",
                            "kind": "relative",
                            "width": 1,
                            "model_offset": 1,
                        },
                        {
                            "name": "constant",
                            "kind": "linear",
                            "width": 1,
                            "model_offset": 2,
                        },
                    ],
                    "normalization": {
                        "file": "stats.json",
                        "embodiment": "robot",
                        "clip": [-5, 5],
                    },
                },
                3,
                base_dir=folder,
            )
            state = torch.tensor([0, 10, 0])
            wire = torch.tensor([[20.0, 12, 8], [30, 12, 8]])
            model, mask = profile.encode_constraint(wire, state=state)
            torch.testing.assert_close(model, torch.tensor([[0.0, 1, 8], [1, 0.5, 8]]))
            torch.testing.assert_close(
                profile.decode(model, mask, state=state)[0], wire
            )
            wire[0, 0] = 90
            self.assertEqual(profile.encode_constraint(wire, state=state)[0][0, 0], 5)
            model[0, 0] = 7
            self.assertEqual(profile.decode(model, mask, state=state)[0][0, 0], 90)

    def test_profile_views_resized_before_geometry_crop(self):
        pixels = torch.arange(2 * 6 * 8 * 3).reshape(2, 6, 8, 3).byte()
        views = [
            {
                "name": "wrist",
                "source": "b",
                "size": [4, 8],
                "geometry_crop": [0.25, 0, 1, 1],
            },
            {"name": "head", "area": 48, "multiple": 2},
        ]
        clips, geom = prepare_views({"head": pixels, "b": pixels.flip([1])}, views)
        self.assertEqual(clips[0].shape, (2, 3, 4, 8))
        self.assertTrue(torch.equal(geom[0], clips[0][:, :, :, 2:]))
        self.assertTrue(torch.equal(geom[1], pixels.permute(0, 3, 1, 2)))

    def test_da3_feature_layer_and_camera_order(self):
        backbone = nn.Module()
        backbone.pretrained = nn.Module()
        backbone.pretrained.blocks = nn.ModuleList(nn.Identity() for _ in range(4))
        backbone.alt_start = 1
        backbone.register_parameter("weight", nn.Parameter(torch.ones(1)))
        tokens = torch.tensor([[[[1.0]], [[2.0]]]])
        backbone.forward = Mock(
            return_value=([(tokens, None), (3 * tokens, None)], None)
        )
        geometry = DA3Encoder(backbone, [4, 2, 4], (14, 14))
        frame = torch.zeros(3, 28, 28, dtype=torch.uint8)
        features = geometry.encode([frame, frame])
        self.assertEqual(backbone.forward.call_args.args[0].shape, (1, 2, 3, 14, 14))
        torch.testing.assert_close(
            features["features"][:, :, 0], torch.tensor([[3.0, 6], [1, 2], [3, 6]])
        )
        self.assertTrue(features["features_valid"].all())
