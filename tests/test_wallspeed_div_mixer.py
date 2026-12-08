"""Unit tests for wallspeed_div_mixer largest-remainder quota conservation and scatter."""

from __future__ import annotations

import unittest

from squash_court_rank.wallspeed_div_mixer import (
    DiversityMixerConfig,
    WallSpeedDivMixerService,
    allocate_largest_remainder_quotas,
)


class TestWallSpeedDivMixer(unittest.TestCase):
    """Validates Hamilton largest-remainder conservation and wall-speed/tint scatter."""

    def _court(self, cid: str, ws: str, tint: str, score: float) -> dict:
        return {
            "court_id": cid,
            "wall_speed_class": ws,
            "glass_tint_grade": tint,
            "fine_score": score,
            "last_mop_epoch_s": 1765110000.0,
            "maint_windows": [],
        }

    def test_largest_remainder_sum_conservation(self) -> None:
        shares = {"slow_high_grip": 0.34, "medium_tour": 0.33, "fast_slick": 0.33}
        for total_k in (1, 2, 5, 7, 10, 11):
            plan = allocate_largest_remainder_quotas(shares, total_slots=total_k)
            self.assertEqual(plan.conserved_sum, total_k)
            self.assertEqual(sum(plan.allocated_quotas.values()), total_k)

    def test_scarce_category_redistributes_without_losing_slots(self) -> None:
        shares = {"slow_high_grip": 0.50, "medium_tour": 0.30, "fast_slick": 0.20}
        avail = {"slow_high_grip": 1, "medium_tour": 4, "fast_slick": 4}
        plan = allocate_largest_remainder_quotas(shares, total_slots=6, available_counts=avail)
        self.assertTrue(plan.capacity_adjusted)
        self.assertEqual(plan.allocated_quotas["slow_high_grip"], 1)
        self.assertEqual(sum(plan.allocated_quotas.values()), 6)

    def test_sliding_window_prevents_monopolized_wallspeed_runs(self) -> None:
        mixer = WallSpeedDivMixerService(
            DiversityMixerConfig(
                wall_speed_quotas={"slow_high_grip": 0.34, "medium_tour": 0.33, "fast_slick": 0.33},
                max_slate_size=6,
                scatter_window_size=3,
                wallspeed_repeat_penalty=0.35,
                tint_repeat_penalty=0.18,
            )
        )
        pool = [
            self._court("S1", "slow_high_grip", "cobalt_broadcast", 0.98),
            self._court("S2", "slow_high_grip", "cobalt_broadcast", 0.97),
            self._court("S3", "slow_high_grip", "cobalt_broadcast", 0.96),
            self._court("M1", "medium_tour", "clear_anti_glare", 0.90),
            self._court("M2", "medium_tour", "frosted_privacy", 0.89),
            self._court("F1", "fast_slick", "frosted_privacy", 0.86),
            self._court("F2", "fast_slick", "clear_anti_glare", 0.85),
        ]
        result = mixer.mix_slate(pool, total_slots=6)
        self.assertEqual(len(result.slate), 6)
        self.assertEqual(result.max_consecutive_wallspeed, 1)
        self.assertEqual(result.realized_wallspeed_counts, {"slow_high_grip": 2, "medium_tour": 2, "fast_slick": 2})

    def test_tint_diversity_penalty_breaks_same_tint_ties(self) -> None:
        mixer = WallSpeedDivMixerService(
            DiversityMixerConfig(
                wall_speed_quotas={"slow_high_grip": 0.5, "medium_tour": 0.5},
                max_slate_size=3,
                scatter_window_size=3,
                wallspeed_repeat_penalty=0.2,
                tint_repeat_penalty=0.3,
            )
        )
        pool = [
            self._court("S1", "slow_high_grip", "cobalt_broadcast", 0.95),
            self._court("M-SAME", "medium_tour", "cobalt_broadcast", 0.90),
            self._court("M-DIFF", "medium_tour", "clear_anti_glare", 0.88),
            self._court("S2", "slow_high_grip", "frosted_privacy", 0.85),
        ]
        result = mixer.mix_slate(pool, total_slots=3)
        self.assertEqual(result.slate[0].court_id, "S1")
        self.assertEqual(result.slate[1].court_id, "M-DIFF")

    def test_empty_pool_returns_zero_slate(self) -> None:
        mixer = WallSpeedDivMixerService()
        result = mixer.mix_slate([], total_slots=6)
        self.assertEqual(len(result.slate), 0)
        self.assertEqual(result.quota_plan.conserved_sum, 0)

    def test_invalid_negative_slots_raises(self) -> None:
        with self.assertRaises(ValueError):
            allocate_largest_remainder_quotas({"slow_high_grip": 1.0}, total_slots=-1)


if __name__ == "__main__":
    unittest.main()
