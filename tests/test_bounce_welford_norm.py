"""Unit tests for bounce_welford_norm online Welford normalization and cancellation guard."""

from __future__ import annotations

import math
import unittest

from squash_court_rank.bounce_welford_norm import (
    BounceWelfordNormService,
    WelfordOnlineTracker,
    merge_welford_stats,
    verify_welford_against_decimal,
)


class TestBounceWelfordNorm(unittest.TestCase):
    """Verifies Welford cancellation resistance, zero-variance eps safety, and Chan merge."""

    def _candidate(self, cid: str, rebound: float, dew: float = 5.0, hum: float = 45.0, fric: float = 0.75) -> dict:
        return {
            "court_id": cid,
            "wall_speed_class": "medium_tour",
            "glass_tint_grade": "clear_anti_glare",
            "rebound_cor_ms": rebound,
            "dew_margin_c": dew,
            "rel_humidity_pct": hum,
            "surface_friction_idx": fric,
            "ball_dot_match": 0.9,
            "skill_alignment": 0.85,
            "base_relevance_logit": 1.5,
            "last_mop_epoch_s": 1765110000.0,
            "maint_windows": [],
        }

    def test_large_offset_cancellation_and_zero_variance(self) -> None:
        shifted = [100000.0 + i * 1e-4 for i in range(1, 21)]
        oracle = verify_welford_against_decimal(shifted)
        self.assertGreaterEqual(oracle["welford_var"], 0.0)
        self.assertLess(oracle["mean_abs_err"], 1e-9)
        self.assertLess(oracle["var_abs_err"], 1e-12)

        const_tracker = WelfordOnlineTracker("rebound_cor_ms", eps=1e-8)
        const_tracker.update_many([100028.5] * 10)
        self.assertEqual(const_tracker.variance, 0.0)
        self.assertAlmostEqual(const_tracker.std_eps, 1e-4, places=10)
        z = const_tracker.normalize_value(100028.5)
        self.assertTrue(math.isfinite(z))
        self.assertEqual(z, 0.0)

    def test_constant_candidates_produce_zero_div_free_batch(self) -> None:
        svc = BounceWelfordNormService(eps=1e-8)
        cands = [
            self._candidate("C1", 100000.0, dew=4.0, hum=50.0, fric=0.72),
            self._candidate("C2", 100000.0, dew=4.0, hum=50.0, fric=0.72),
            self._candidate("C3", 100000.0, dew=4.0, hum=50.0, fric=0.72),
        ]
        batch = svc.normalize_candidates(cands, use_frozen_baseline=False)
        self.assertEqual(len(batch.zero_variance_features), 4)
        for vec in batch.vectors:
            self.assertEqual(vec.rebound_z, 0.0)
            self.assertEqual(vec.dew_margin_z, 0.0)
            self.assertEqual(vec.telemetry_l2_norm, 0.0)

    def test_chan_parallel_merge_matches_single_pass(self) -> None:
        left_vals = [100024.1, 100025.4, 100027.8, 100029.0]
        right_vals = [100030.2, 100031.5, 100033.1]
        t_left = WelfordOnlineTracker("rebound_cor_ms")
        t_right = WelfordOnlineTracker("rebound_cor_ms")
        t_all = WelfordOnlineTracker("rebound_cor_ms")
        t_left.update_many(left_vals)
        t_right.update_many(right_vals)
        t_all.update_many(left_vals + right_vals)

        merged = merge_welford_stats(t_left.snapshot(), t_right.snapshot())
        self.assertEqual(merged.count, t_all.count)
        self.assertAlmostEqual(merged.mean, t_all.mean, places=10)
        self.assertAlmostEqual(merged.variance, t_all.variance, places=10)

    def test_frozen_baseline_ignores_batch_siblings(self) -> None:
        svc = BounceWelfordNormService()
        svc.load_baseline_stats(
            {
                "rebound_cor_ms": {"count": 100, "mean": 100028.0, "m2": 900.0},
                "dew_margin_c": {"count": 100, "mean": 5.0, "m2": 400.0},
                "rel_humidity_pct": {"count": 100, "mean": 45.0, "m2": 1600.0},
                "surface_friction_idx": {"count": 100, "mean": 0.75, "m2": 1.0},
            }
        )
        solo = svc.normalize_candidates([self._candidate("SOLO", 100031.0)], use_frozen_baseline=True)
        pair = svc.normalize_candidates(
            [self._candidate("SOLO", 100031.0), self._candidate("EXTREME", 100090.0)],
            use_frozen_baseline=True,
        )
        self.assertEqual(solo.vectors[0].rebound_z, pair.vectors[0].rebound_z)
        self.assertEqual(solo.vectors[0].telemetry_l2_norm, pair.vectors[0].telemetry_l2_norm)

    def test_z_score_symmetric_clipping(self) -> None:
        svc = BounceWelfordNormService(z_clip=4.0)
        svc.load_baseline_stats(
            {
                "rebound_cor_ms": {"count": 100, "mean": 100028.0, "m2": 100.0},
                "dew_margin_c": {"count": 100, "mean": 5.0, "m2": 100.0},
                "rel_humidity_pct": {"count": 100, "mean": 45.0, "m2": 100.0},
                "surface_friction_idx": {"count": 100, "mean": 0.75, "m2": 1.0},
            }
        )
        batch = svc.normalize_candidates([self._candidate("C-OUT", 100500.0)], use_frozen_baseline=True)
        self.assertEqual(batch.vectors[0].rebound_z, 4.0)

    def test_nonfinite_observation_raises_value_error(self) -> None:
        tracker = WelfordOnlineTracker("dew_margin_c")
        with self.assertRaises(ValueError):
            tracker.update(float("inf"))


if __name__ == "__main__":
    unittest.main()
