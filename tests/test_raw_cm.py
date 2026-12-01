import unittest

import torch

from motubrain2.model.consistency import cm_step, noise_grid
from motubrain2.inference.sampling import sample


class RawConsistencyTests(unittest.TestCase):
    def test_cm_grid_and_transition(self):
        self.assertEqual(noise_grid(4, 1), (1.0, 0.75, 0.5, 0.25, 0.0))
        self.assertGreater(noise_grid(4, 6)[1], 0.75)
        x = torch.tensor([2.0, 3.0])
        v = torch.tensor([1.0, 1.0])
        gen = torch.Generator().manual_seed(10)
        expected_noise = torch.randn(x.shape, generator=gen)
        gen.manual_seed(10)
        torch.testing.assert_close(
            cm_step(x, v, 0.75, 0.5, generator=gen),
            0.5 * (x - 0.75 * v + expected_noise),
        )
        torch.testing.assert_close(cm_step(x, v, 0.75, 0), x - 0.75 * v)

    def test_released_stream_order_memory_and_rng_across_requests(self):
        def velocity(v, a, tv, ta, batch):
            return (v * 0.73 + 0.97).bfloat16(), (a * 0.27 - 0.19).bfloat16()

        devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
        for device in devices:
            video = torch.arange(18, device=device).reshape(1, 6, 3).float() / 33
            action = torch.arange(6, device=device).reshape(1, 3, 2).float() / 17
            observed = torch.tensor(
                [[True, True, False, True, True, False]], device=device
            )
            valid = torch.ones_like(action, dtype=torch.bool)
            valid[:, 1, 0] = False
            batch = {"video": video, "observed": observed, "action_valid": valid}
            for sparse in (False, True):
                with self.subTest(device=device, sparse=sparse):
                    # The two cameras each have one internal memory token when sparse.
                    query = (
                        torch.tensor([1, 2, 4, 5], device=device)
                        if sparse
                        else slice(None)
                    )
                    real = torch.Generator(device=device).manual_seed(71)
                    oracle = torch.Generator(device=device).manual_seed(71)
                    vt, at = noise_grid(3, 6.0), noise_grid(3, 1.0)
                    for _ in range(2):
                        output = sample(
                            velocity,
                            batch,
                            video,
                            action,
                            steps=3,
                            sampler="consistency",
                            raw_video_query=query,
                            generator=real,
                        )
                        # Unbatched solver storage uses [action coordinates, horizon] then [tokens, channels].
                        v, a = video[0].clone(), action[0].masked_fill(~valid[0], 0)
                        for i in range(3):
                            dv, da = velocity(v, a, None, None, batch)
                            na = torch.randn((2, 3), device=device, generator=oracle).T
                            nv = torch.randn(
                                (len(v[query]), 3), device=device, generator=oracle
                            )
                            a = (1 - at[i + 1]) * (a - at[i] * da.float()) + at[
                                i + 1
                            ] * na
                            v[query] = (1 - vt[i + 1]) * (
                                v[query] - vt[i] * dv[query].float()
                            ) + vt[i + 1] * nv
                            a[~valid[0]] = 0
                            v[observed[0]] = video[0, observed[0]]
                        torch.testing.assert_close(output[0][0], v, rtol=0, atol=0)
                        torch.testing.assert_close(output[1][0], a, rtol=0, atol=0)
                        self.assertTrue(
                            torch.equal(real.get_state(), oracle.get_state())
                        )
