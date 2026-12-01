import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from safetensors.torch import load_file, save_file

from motubrain2.checkpoints.convert import _architecture, _checkpoint_key, _sampling, convert
from motubrain2.inference.sampling import sample, sampling_options
from motubrain2.checkpoints.io import load_model, save_bundle
from motubrain2.data.raw import resolve_profile
from motubrain2.model import ModelConfig, WorldActionModel


class ConvertTests(unittest.TestCase):
    def test_embedded_profiles_round_trip_for_both_samplers(self):
        cfg = ModelConfig(video_dim=4, action_dim=2, text_dim=6, width=16,
                          heads=1, depth=1, ffn_dim=16)
        weights = WorldActionModel(cfg).state_dict()
        first = {"action": {"normalization": {"file": "stats.json"}}}
        profiles = {"first": first, "second": {"action": {"fields": []}}}
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "stats.json").write_text("{}")
            for sampler, steps in (("euler", 30), ("consistency", 4)):
                source = root / sampler
                saved = _sampling(sampler, steps, 6, 1)
                save_bundle(cfg, weights, source, sampling=saved,
                            embodiments=profiles, asset_source=root)
                converted = root / (sampler + "-copy")
                convert(source, converted, sampler=sampler, steps=steps,
                        video_shift=6, action_shift=1)
                for bundle in (source, converted):
                    self.assertEqual(load_model(bundle).config.action_dim, 2)
                    self.assertEqual(sampling_options(bundle)["steps"], steps)
                    self.assertEqual((bundle / "stats.json").read_text(), "{}")
                    args = SimpleNamespace(model=bundle, embodiment="first")
                    self.assertEqual(resolve_profile(args), (first, bundle))
                    args.embodiment = "second"
                    self.assertEqual(resolve_profile(args)[0], profiles["second"])
                    args.embodiment = "missing"
                    with self.assertRaisesRegex(ValueError, "unknown embodiment"):
                        resolve_profile(args)
            legacy = root / "legacy"
            save_bundle(cfg, weights, legacy)
            external = root / "external.json"
            external.write_text(json.dumps(first))
            args = SimpleNamespace(model=legacy, profile=external)
            self.assertEqual(resolve_profile(args), (first, root))
            args.embodiment = "first"
            with self.assertRaisesRegex(ValueError, "exactly one"):
                resolve_profile(args)

    def test_published_key_names(self):
        for native, exported in {
            "null_text": "c_embed.y_embedding",
            "video_input.0.weight": "patch_embed.0.weight",
            "action_output.scale.1.bias": "final_layer.a_adaln_modulation.1.bias",
            "blocks.3.streams.0.query_norm.weight": "vidu_blocks.3.self_attention.q_layernorm.weight",
            "blocks.7.streams.1.projection.weight": "vidu_blocks.7.self_attention.a_proj.weight",
            "blocks.9.features.key_norm.weight": "vidu_blocks.9.self_attention.condition_proxies.geometry.k_norm.weight",
            "blocks.2.streams.2.up.weight": "vidu_blocks.2.c_mlp.linear_fc1.weight",
        }.items():
            with self.subTest(native=native):
                self.assertEqual(_checkpoint_key(native), exported)

    def test_shifted_euler_bundle_and_steps(self):
        with TemporaryDirectory() as workspace:
            bundle = Path(workspace)
            meta = _sampling("euler", 2, 6.0, 1.0)
            (bundle / "sampling.json").write_text(json.dumps(meta))
            options = sampling_options(bundle)
            self.assertEqual(options["video_shift"], 6.0)
            self.assertEqual(
                sampling_options(bundle, action_shift=3.0)["action_shift"], 3.0
            )
            with self.assertRaises(ValueError):
                sampling_options(bundle, video_shift=float("nan"))

            video = torch.tensor([[[1.0], [2.0]]])
            action = torch.tensor([[[3.0]]])
            batch = {
                "video": video,
                "observed": torch.zeros((1, 2), dtype=torch.bool),
                "action_valid": torch.ones_like(action, dtype=torch.bool),
            }
            calls = []

            def velocity(v, a, tv, ta, _):
                calls.append((tv.item(), ta.item(), v.clone(), a.clone()))
                return tv.reshape(-1, 1, 1).expand_as(v), ta.reshape(
                    -1, 1, 1
                ).expand_as(a)

            rng = torch.Generator().manual_seed(37)
            original_rng = rng.get_state()
            v, a = sample(velocity, batch, video, action, generator=rng, **options)
            # The saved BF16 schedule rounds 6/7 to 0.85546875.
            midpoint = 0.85546875
            self.assertEqual([(c[0], c[1]) for c in calls], [(1, 1), (midpoint, 0.5)])
            torch.testing.assert_close(calls[1][2], video - (1 - midpoint))
            torch.testing.assert_close(calls[1][3], action - 0.5)
            torch.testing.assert_close(v, video - (1 - midpoint) - midpoint**2)
            torch.testing.assert_close(a, action - 0.5 - 0.5**2)
            self.assertTrue(torch.equal(original_rng, rng.get_state()))

    def test_uniform_euler_preserves_native_trajectory(self):
        initial = torch.tensor([[[0.12345], [-0.35]]])
        batch = {
            "video": initial,
            "observed": torch.zeros((1, 2), dtype=torch.bool),
            "action_valid": torch.ones_like(initial, dtype=torch.bool),
        }

        def predict(v, a, tv, ta, _):
            return v * 0.7 + tv[:, None, None], a * 0.3 - ta[:, None, None]

        v, a = initial, initial
        for i in range(7):
            time = initial.new_tensor([1 - i / 7])
            dv, da = predict(v, a, time, time, batch)
            v, a = v - dv / 7, a - da / 7
        for shifts in ({}, {"video_shift": 1, "action_shift": 1}):
            new_v, new_a = sample(predict, batch, initial, initial, steps=7, **shifts)
            self.assertTrue(torch.equal(v, new_v))
            self.assertTrue(torch.equal(a, new_a))

    def test_release_architecture(self):
        with TemporaryDirectory() as workspace:
            path = Path(workspace) / "config.json"
            values = {
                "model": {
                    "patch_size": 1,
                    "v_in_channels": 48,
                    "hidden_size": 4096,
                    "ffn_hidden_size": 10880,
                    "text_dim": 3584,
                    "caption_length": 4096,
                    "num_layers": 24,
                    "num_attention_heads": 32,
                    "hidden_size_per_attention_head": 128,
                    "action_dim": 12,
                    "action_mask_concat": False,
                    "rope_interpolate_factor": 24,
                    "bridge_layer_range": [6, 24],
                    "v2a": True,
                    "multiview_rope_mode": "per_view",
                    "action_conditions": {
                        "geometry": {"layers": [10, 12], "feature_dim": 1024}
                    },
                    "view_embed_mode": "additive",
                    "view_embed_names": ["cam_high", "cam_right_wrist", "cam_side"],
                }
            }
            path.write_text(json.dumps(values))
            cfg = _architecture(path)
            self.assertEqual(cfg.video_dim, 48)
            self.assertEqual(cfg.action_dim, 12)
            self.assertFalse(cfg.mask_embedding)
            self.assertEqual(cfg.feature_layers, (9, 11))
            self.assertEqual(cfg.action_frequency_scale, 1 / 24)
            self.assertEqual(cfg.video_rope, (32, 48, 48))
            self.assertEqual(cfg.bridge_end, 24)

    def test_round_trip_and_reject_wrong_shape(self):
        with TemporaryDirectory() as workspace:
            root = Path(workspace)
            weights = root / "snapshot" / "ckpts" / "step.safetensors"
            weights.parent.mkdir(parents=True)
            cfg = ModelConfig(
                video_dim=4,
                action_dim=2,
                text_dim=6,
                width=16,
                heads=1,
                depth=2,
                ffn_dim=16,
                feature_dim=2,
                feature_layers=(1,),
                view_count=2,
                null_text_length=3,
            )
            config = weights.parent.parent / "config.json"
            config.write_text(json.dumps(asdict(cfg)))
            native = WorldActionModel(cfg).to(torch.bfloat16).state_dict()
            source = {_checkpoint_key(k): v for k, v in native.items()}
            save_file(source, weights)
            output = root / "converted"
            options = dict(
                sampler="consistency", steps=4, video_shift=5.0, action_shift=2.0
            )
            archived = load_model(weights).state_dict()
            self.assertEqual(sampling_options(weights, **options), options)
            convert(root / "snapshot", output, **options)
            self.assertEqual(sampling_options(output), options)
            loaded = load_model(output)
            for k, v in loaded.state_dict().items():
                self.assertEqual(v.dtype, native[k].dtype)
                self.assertTrue(torch.equal(v, native[k]), k)
                self.assertTrue(torch.equal(archived[k], native[k]), k)
            with self.assertRaises(FileExistsError):
                convert(root / "snapshot", output, **options)
            wrong = root / "wrong.safetensors"
            source["patch_embed.0.weight"] = source["patch_embed.0.weight"].flatten()
            save_file(source, wrong)
            with self.assertRaisesRegex(ValueError, "has shape"):
                convert(wrong, root / "failed", config=config, **options)
            self.assertFalse((root / "failed").exists())
            self.assertEqual(
                load_file(output / "model.safetensors").keys(), native.keys()
            )
