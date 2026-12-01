import unittest

import torch

from motubrain2.model.consistency import noise_grid
from motubrain2.inference.sampling import sample
from motubrain2.model import ModelConfig, WorldActionModel


class RTCSamplingTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(93)
        self.video = torch.randn(2, 4, 4, generator=generator)
        self.action = torch.randn(2, 3, 3, generator=generator)
        self.batch = {
            "video": self.video + 7,
            "video_positions": torch.randint(3, (2, 4, 3), generator=generator),
            "text": torch.randn(2, 2, 5, generator=generator),
            "text_valid": torch.tensor([[True, True], [True, False]]),
            "observed": torch.tensor([[True, False, False, False]] * 2),
            "action_valid": torch.tensor([[[True, True, False]] * 3] * 2),
        }

    def test_each_solver_locks_prefix_with_zero_time_at_every_step(self):
        prefix = self.action[:, :2] + 4
        expected = prefix.masked_fill(~self.batch["action_valid"][:, :2], 0)

        for solver in ("euler", "consistency"):
            with self.subTest(solver=solver):
                times = iter(noise_grid(4, 1)[:-1])

                def velocity(v, a, tv, ta, batch):
                    future_time = next(times)
                    torch.testing.assert_close(a[:, :2], expected, rtol=0, atol=0)
                    torch.testing.assert_close(
                        ta, torch.tensor([[0.0, 0.0, future_time]] * 2)
                    )
                    torch.testing.assert_close(v[:, 0], self.batch["video"][:, 0])
                    return torch.ones_like(v), torch.ones_like(a)

                _, action = sample(
                    velocity,
                    self.batch,
                    self.video,
                    self.action,
                    steps=4,
                    sampler=solver,
                    generator=torch.Generator().manual_seed(11),
                    action_prefix=prefix,
                )
                torch.testing.assert_close(action[:, :2], expected, rtol=0, atol=0)
                self.assertFalse(torch.equal(action[:, 2], self.action[:, 2]))
                self.assertEqual(action[:, :, 2].count_nonzero().item(), 0)
                self.assertEqual(list(times), [])

    def test_empty_prefix_keeps_scalar_path_and_rtc_keeps_cm_rng_draw_count(self):
        def velocity(v, a, tv, ta, batch):
            return v * 0.4, a * 0.3

        rng_states = []
        predictions = []
        for prefix in (None, self.action[:, :0], self.action[:, :1]):
            rng = torch.Generator().manual_seed(7)
            predictions.append(
                sample(
                    velocity,
                    self.batch,
                    self.video,
                    self.action,
                    steps=4,
                    sampler="consistency",
                    generator=rng,
                    raw_video_query=slice(None),
                    action_prefix=prefix,
                )
            )
            rng_states.append(rng.get_state())
        torch.testing.assert_close(predictions[0], predictions[1], atol=0, rtol=0)
        for state in rng_states[1:]:
            torch.testing.assert_close(state, rng_states[0], atol=0, rtol=0)

    def test_prefix_must_fit_model_horizon(self):
        with self.assertRaisesRegex(ValueError, "action prefix must fit"):
            sample(
                None,
                self.batch,
                self.video,
                self.action,
                steps=1,
                action_prefix=torch.zeros(2, 4, 3),
            )

    @torch.inference_mode()
    def test_per_token_timing_matches_scalar_when_uniform_and_modulates_actions(self):
        torch.manual_seed(83)
        model = WorldActionModel(ModelConfig(4, 3, 5, 32, 2, 2, 32)).eval()
        video_time = torch.tensor([0.25, 0.75])
        action_time = torch.tensor([0.5, 0.875])
        scalar = model(self.video, self.action, video_time, action_time, self.batch)
        times = action_time[:, None].expand_as(self.action[..., 0]).clone()
        uniform = model(self.video, self.action, video_time, times, self.batch)
        torch.testing.assert_close(uniform, scalar, atol=1e-6, rtol=1e-5)

        times[:, :2] = 0
        mixed = model(self.video, self.action, video_time, times, self.batch)
        torch.testing.assert_close(mixed[0], uniform[0], atol=0, rtol=0)
        self.assertFalse(torch.allclose(mixed[1], uniform[1]))
