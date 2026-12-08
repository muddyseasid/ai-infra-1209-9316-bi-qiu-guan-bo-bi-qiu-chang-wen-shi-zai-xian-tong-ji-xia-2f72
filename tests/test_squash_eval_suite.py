"""Unit tests for squash_eval_suite NDCG@k, ILD diversity, and maintenance window compliance."""

from __future__ import annotations

import unittest

from squash_court_rank.squash_eval_suite import (
    SquashEvalSuiteService,
    compute_ild,
    compute_max_consecutive_wallspeed,
    compute_ndcg_at_k,
    compute_window_compliance_rate,
)


class TestSquashEvalSuite(unittest.TestCase):
    """Validates offline ranking metrics, empty-relevance handling, ILD, and compliance checks."""

    def test_ndcg_at_k_perfect_ordering_equals_one(self) -> None:
        ndcg, empty = compute_ndcg_at_k(
            ["C1", "C2", "C3"],
            {"C1": 3.0, "C2": 2.0, "C3": 1.0},
            k=3,
        )
        self.assertFalse(empty)
        self.assertAlmostEqual(ndcg, 1.0, places=7)

    def test_ndcg_empty_relevance_avoids_zero_division(self) -> None:
        ndcg, empty = compute_ndcg_at_k(["C1", "C2"], {}, k=3)
        self.assertTrue(empty)
        self.assertEqual(ndcg, 0.0)

    def test_ild_rewards_diverse_wall_speed_and_tint(self) -> None:
        homogeneous = [
            {"wall_speed_class": "slow_high_grip", "glass_tint_grade": "cobalt_broadcast"},
            {"wall_speed_class": "slow_high_grip", "glass_tint_grade": "cobalt_broadcast"},
            {"wall_speed_class": "slow_high_grip", "glass_tint_grade": "cobalt_broadcast"},
        ]
        diverse = [
            {"wall_speed_class": "slow_high_grip", "glass_tint_grade": "cobalt_broadcast"},
            {"wall_speed_class": "medium_tour", "glass_tint_grade": "clear_anti_glare"},
            {"wall_speed_class": "fast_slick", "glass_tint_grade": "frosted_privacy"},
        ]
        self.assertEqual(compute_ild(homogeneous), 0.0)
        self.assertEqual(compute_ild(diverse), 1.0)

    def test_window_compliance_uses_half_open_intervals(self) -> None:
        slate = [
            {
                "court_id": "C-TOUCH",
                "maint_windows": [{"start_utc": "2026-12-07T13:00:00Z", "end_utc": "2026-12-07T14:00:00Z"}],
            },
            {
                "court_id": "C-OVERLAP",
                "maint_windows": [{"start_utc": "2026-12-07T14:30:00Z", "end_utc": "2026-12-07T15:00:00Z"}],
            },
        ]
        rate = compute_window_compliance_rate(slate, "2026-12-07T14:00:00Z", 45)
        self.assertAlmostEqual(rate, 0.5, places=6)

    def test_max_consecutive_wallspeed_run_length(self) -> None:
        slate = [
            {"wall_speed_class": "slow_high_grip"},
            {"wall_speed_class": "slow_high_grip"},
            {"wall_speed_class": "medium_tour"},
        ]
        self.assertEqual(compute_max_consecutive_wallspeed(slate), 2)

    def test_suite_evaluation_aggregates_lifts_and_empty_count(self) -> None:
        svc = SquashEvalSuiteService()
        report = svc.evaluate_suite(
            {
                "suite_id": "unit-suite",
                "k": 3,
                "cases": [
                    {
                        "query_id": "Q1",
                        "requested_slot_utc": "2026-12-07T14:00:00Z",
                        "slot_duration_min": 45,
                        "target_quotas": {"slow_high_grip": 1, "medium_tour": 1, "fast_slick": 1},
                        "relevance_grades": {"C1": 3, "C2": 2, "C3": 2},
                        "baseline_slate": [
                            {"court_id": "C1", "wall_speed_class": "slow_high_grip", "glass_tint_grade": "cobalt_broadcast", "maint_windows": []},
                            {"court_id": "C4", "wall_speed_class": "slow_high_grip", "glass_tint_grade": "cobalt_broadcast", "maint_windows": [{"start_utc": "2026-12-07T14:15:00Z", "end_utc": "2026-12-07T15:00:00Z"}]},
                            {"court_id": "C2", "wall_speed_class": "medium_tour", "glass_tint_grade": "clear_anti_glare", "maint_windows": []},
                        ],
                        "reranked_slate": [
                            {"court_id": "C1", "wall_speed_class": "slow_high_grip", "glass_tint_grade": "cobalt_broadcast", "maint_windows": []},
                            {"court_id": "C2", "wall_speed_class": "medium_tour", "glass_tint_grade": "clear_anti_glare", "maint_windows": []},
                            {"court_id": "C3", "wall_speed_class": "fast_slick", "glass_tint_grade": "frosted_privacy", "maint_windows": []},
                        ],
                    },
                    {
                        "query_id": "Q2-EMPTY",
                        "requested_slot_utc": "2026-12-07T14:00:00Z",
                        "slot_duration_min": 45,
                        "target_quotas": {"medium_tour": 1},
                        "relevance_grades": {},
                        "baseline_slate": [{"court_id": "C2", "wall_speed_class": "medium_tour", "glass_tint_grade": "clear_anti_glare", "maint_windows": []}],
                        "reranked_slate": [{"court_id": "C2", "wall_speed_class": "medium_tour", "glass_tint_grade": "clear_anti_glare", "maint_windows": []}],
                    },
                ],
            }
        )
        self.assertEqual(report.total_queries, 2)
        self.assertEqual(report.scored_ndcg_queries, 1)
        self.assertEqual(report.empty_relevance_queries, 1)
        self.assertGreater(report.ild_lift, 0.0)
        self.assertGreater(report.compliance_lift, 0.0)


if __name__ == "__main__":
    unittest.main()
