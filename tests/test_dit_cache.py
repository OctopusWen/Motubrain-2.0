import unittest
from argparse import Namespace

import torch

from motubrain2.inference.dit_cache import DiTCache, DiTCacheConfig
from motubrain2.inference.sampling import sample


class DiTCacheTests(unittest.TestCase):
    def test_checkpoint_defaults_and_explicit_overrides(self):
        base = dict(sampler="euler", steps=30, video_shift=6, action_shift=1)
        distill = dict(sampler="consistency", steps=4, video_shift=6, action_shift=1)
        defaults = DiTCacheConfig(threshold=0.95, threshold_2=0.93)
        for recipe, expected in (
            (base, defaults),
            (distill, DiTCacheConfig()),
            ({**base, "steps": 16}, DiTCacheConfig()),
        ):
            for enabled, result in (
                (None, expected),
                (False, DiTCacheConfig()),
                (True, defaults),
            ):
                options = Namespace(dit_cache_enabled=enabled, steps=2)
                self.assertEqual(DiTCacheConfig.for_recipe(options, recipe), result)
        custom = Namespace(dit_cache_threshold=0.7)
        self.assertEqual(
            DiTCacheConfig.for_recipe(custom, base), DiTCacheConfig(threshold=0.7)
        )
        custom.dit_cache_enabled = False
        self.assertEqual(DiTCacheConfig.for_recipe(custom, base), DiTCacheConfig())

    def test_two_thresholds_and_damped_joint_extrapolation(self):
        for threshold, expected in ((0.95, [0, 1, 2, 6]), (1.0, [0, 1, 2, 4, 6])):
            cache = DiTCache(DiTCacheConfig(threshold=threshold, threshold_2=0.9))
            forwards = []
            for i in range(8):

                def predict():
                    forwards.append(i)
                    return torch.tensor([float(i + 1)]), torch.tensor(
                        [float(10 - 2 * i)]
                    )

                video, action = cache.step(i, torch.tensor(1 - i / 8), predict)
                if i == 3:
                    self.assertEqual((video.item(), action.item()), (3.25, 5.5))
            self.assertEqual(forwards, expected)

    def test_four_step_solver_preserves_rng_and_constraints(self):
        video = torch.zeros(1, 3, 1)
        action = torch.zeros(1, 2, 2)
        batch = dict(
            video=video,
            observed=torch.tensor([[True, False, False]]),
            action_valid=torch.tensor([[[True, False], [True, False]]]),
        )
        prefix = torch.tensor([[[3.0, 0.0]]])
        config = DiTCacheConfig(threshold=0.95)

        def run(cache_config):
            calls = 0

            def predict(v, a, *args):
                nonlocal calls
                calls += 1
                return torch.ones_like(v), torch.ones_like(a)

            rng = torch.Generator().manual_seed(42)
            v, a = sample(
                predict,
                batch,
                video,
                action,
                steps=4,
                sampler="consistency",
                raw_video_query=slice(None),
                generator=rng,
                action_prefix=prefix,
                dit_cache=cache_config,
            )
            self.assertEqual(calls, 4 if cache_config is None else 3)
            torch.testing.assert_close(a[:, :1], prefix)
            self.assertTrue(torch.equal(v[:, 0], video[:, 0]))
            self.assertFalse(a[:, :, 1].any())
            return v, a, rng.get_state()

        baseline = run(None)
        for _ in range(2):
            for actual, expected in zip(run(config), baseline):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_invalid_settings(self):
        for kwargs in (
            dict(threshold_2=0.93),
            dict(threshold=float("nan")),
            dict(skip_steps=0),
            dict(damping=-1),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                DiTCacheConfig(**kwargs)
