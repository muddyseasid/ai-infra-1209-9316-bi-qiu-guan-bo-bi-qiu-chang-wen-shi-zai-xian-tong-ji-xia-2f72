"""Unit tests for dehumid_maint_rerank half-open UTC intervals and freshness reranking."""

from __future__ import annotations

import unittest

from squash_court_rank.dehumid_maint_rerank import (
    DehumidMaintRerankService,
    DehumidPolicyConfig,
    DehumidWindowSpec,
    intervals_overlap_half_open,
    to_utc_epoch,
)


class TestDehumidMaintRerank(unittest.TestCase):
    """Validates half-open [start, end) maintenance exclusion, freshness decay, and cache rebuild."""

    def _slot(
        self,
        cid: str,
        mixed_score: float,
        last_mop_utc: str,
        wing: str = "main_hall",
        windows: list[dict] | None = None,
    ) -> dict:
        _, mop_ep = to_utc_epoch(last_mop_utc)
        return {
            "court_id": cid,
            "court_wing": wing,
            "wall_speed_class": "medium_tour",
            "glass_tint_grade": "clear_anti_glare",
            "mixed_score": mixed_score,
            "last_mop_epoch_s": mop_ep,
            "maint_windows": windows or [],
        }

    def test_boundary_touch_not_excluded(self) -> None:
        _, w0 = to_utc_epoch("2026-12-07T13:00:00Z")
        _, w1 = to_utc_epoch("2026-12-07T14:00:00Z")
        _, r0 = to_utc_epoch("2026-12-07T14:00:00Z")
        _, r1 = to_utc_epoch("2026-12-07T14:45:00Z")
        self.assertFalse(intervals_overlap_half_open(r0, r1, w0, w1))

        svc = DehumidMaintRerankService(DehumidPolicyConfig(config_hash="h1"))
        res = svc.rerank_with_windows(
            [
                self._slot(
                    "GL-TOUCH",
                    0.90,
                    "2026-12-07T13:50:00Z",
                    windows=[{"window_id": "MW-TOUCH", "start_utc": "2026-12-07T13:00:00Z", "end_utc": "2026-12-07T14:00:00Z"}],
                )
            ],
            requested_slot_start_utc="2026-12-07T14:00:00Z",
            slot_duration_min=45,
        )
        self.assertEqual(len(res.final_slate), 1)
        self.assertEqual(len(res.excluded_courts), 0)

    def test_interior_overlap_excludes_court_with_reason(self) -> None:
        svc = DehumidMaintRerankService(DehumidPolicyConfig(config_hash="h1"))
        res = svc.rerank_with_windows(
            [
                self._slot(
                    "GL-BUSY",
                    0.95,
                    "2026-12-07T13:30:00Z",
                    windows=[{"window_id": "MW-MID", "start_utc": "2026-12-07T14:30:00Z", "end_utc": "2026-12-07T15:00:00Z"}],
                )
            ],
            requested_slot_start_utc="2026-12-07T14:00:00Z",
            slot_duration_min=45,
        )
        self.assertEqual(len(res.final_slate), 0)
        self.assertEqual(len(res.excluded_courts), 1)
        self.assertEqual(res.excluded_courts[0].reason_code, "EXCLUDED_DEHUMID_WINDOW")
        self.assertEqual(res.excluded_courts[0].window_id, "MW-MID")

    def test_global_wing_hvac_window_excludes_matching_wing_only(self) -> None:
        cfg = DehumidPolicyConfig(
            config_hash="h-wing",
            global_dehumid_windows=(
                DehumidWindowSpec(
                    window_id="HVAC-SHOW",
                    court_wing="show_glass",
                    start_utc="2026-12-07T14:10:00Z",
                    end_utc="2026-12-07T14:50:00Z",
                ),
            ),
        )
        svc = DehumidMaintRerankService(cfg)
        res = svc.rerank_with_windows(
            [
                self._slot("GL-SHOW", 0.90, "2026-12-07T13:45:00Z", wing="show_glass"),
                self._slot("GL-EAST", 0.88, "2026-12-07T13:45:00Z", wing="east_bay"),
            ],
            requested_slot_start_utc="2026-12-07T14:00:00Z",
            slot_duration_min=45,
        )
        self.assertEqual([s.court_id for s in res.final_slate], ["GL-EAST"])
        self.assertEqual([e.court_id for e in res.excluded_courts], ["GL-SHOW"])

    def test_freshness_decay_promotes_recently_mopped_glass(self) -> None:
        svc = DehumidMaintRerankService(DehumidPolicyConfig(config_hash="h-fresh", freshness_decay_per_hour=0.25))
        res = svc.rerank_with_windows(
            [
                self._slot("GL-STALE", 0.88, "2026-12-07T06:00:00Z"),
                self._slot("GL-FRESH", 0.86, "2026-12-07T13:55:00Z"),
            ],
            requested_slot_start_utc="2026-12-07T14:00:00Z",
            slot_duration_min=45,
        )
        self.assertEqual([s.court_id for s in res.final_slate], ["GL-FRESH", "GL-STALE"])
        self.assertGreater(res.final_slate[0].freshness_factor, res.final_slate[1].freshness_factor)

    def test_timezone_offset_equivalence_for_slot_and_window(self) -> None:
        svc = DehumidMaintRerankService(DehumidPolicyConfig(config_hash="h-tz"))
        res = svc.rerank_with_windows(
            [
                self._slot(
                    "GL-TZ",
                    0.90,
                    "2026-12-07T13:00:00Z",
                    windows=[{"window_id": "MW-8", "start_utc": "2026-12-07T22:15:00+08:00", "end_utc": "2026-12-07T23:00:00+08:00"}],
                )
            ],
            requested_slot_start_utc="2026-12-07T22:00:00+08:00",
            slot_duration_min=45,
        )
        self.assertEqual(len(res.excluded_courts), 1)
        self.assertEqual(res.requested_slot_start_utc, "2026-12-07T14:00:00Z")

    def test_schedule_cache_invalidates_on_config_hash_change(self) -> None:
        svc = DehumidMaintRerankService(DehumidPolicyConfig(config_hash="h-1"))
        builds = svc.cache_rebuild_count
        svc.invalidate_for_config(DehumidPolicyConfig(config_hash="h-2"))
        self.assertEqual(svc.cache_rebuild_count, builds + 1)
        res = svc.rerank_with_windows([], "2026-12-07T14:00:00Z", 45)
        self.assertEqual(res.config_hash, "h-2")


if __name__ == "__main__":
    unittest.main()
