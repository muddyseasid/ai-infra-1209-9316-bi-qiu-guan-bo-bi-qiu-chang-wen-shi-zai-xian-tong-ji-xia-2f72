"""Unit tests for player_ctx_prep booking intake and telemetry validation."""

from __future__ import annotations

import math
import unittest

from squash_court_rank.player_ctx_prep import (
    CourtDiagnosticCode,
    PlayerCtxPrepService,
    parse_utc_timestamp,
)


class TestPlayerCtxPrep(unittest.TestCase):
    """Validates player context parsing, ball-dot affinity, and dirty candidate isolation."""

    def setUp(self) -> None:
        self.svc = PlayerCtxPrepService()
        self.base_player = {
            "player_id": "MEM-101",
            "skill_tier": "club_a",
            "preferred_ball_dot": "double_yellow",
            "requested_slot_utc": "2026-12-07T22:00:00+08:00",
            "slot_duration_min": 45,
            "warm_up_temp_c": 21.0,
        }

    def _valid_court(self, court_id: str = "GL-01") -> dict:
        return {
            "court_id": court_id,
            "court_wing": "show_glass",
            "wall_speed_class": "slow_high_grip",
            "glass_tint_grade": "cobalt_broadcast",
            "ball_dot_compat": ["double_yellow", "single_yellow"],
            "rebound_cor_ms": 100027.5,
            "panel_temp_c": 21.5,
            "dew_point_c": 15.0,
            "rel_humidity_pct": 45.0,
            "surface_friction_idx": 0.80,
            "base_relevance_logit": 2.1,
            "last_mop_utc": "2026-12-07T13:15:00Z",
            "maint_windows": [],
        }

    def test_utc_offset_normalization_matches_zulu(self) -> None:
        iso_plus8, ep_plus8 = parse_utc_timestamp("2026-12-07T22:00:00+08:00")
        iso_z, ep_z = parse_utc_timestamp("2026-12-07T14:00:00Z")
        self.assertEqual(iso_plus8, "2026-12-07T14:00:00Z")
        self.assertEqual(iso_plus8, iso_z)
        self.assertAlmostEqual(ep_plus8, ep_z, places=6)

    def test_valid_intake_computes_dew_margin_and_fingerprint(self) -> None:
        report = self.svc.intake_request(
            {
                "request_id": "REQ-1",
                "player": self.base_player,
                "candidates": [self._valid_court("GL-01"), self._valid_court("GL-02")],
            }
        )
        self.assertEqual(len(report.accepted_candidates), 2)
        self.assertEqual(len(report.rejected_candidates), 0)
        self.assertAlmostEqual(report.accepted_candidates[0].dew_margin_c, 6.5, places=6)
        self.assertEqual(len(report.context_fingerprint), 64)

    def test_duplicate_court_id_is_isolated_deterministically(self) -> None:
        report = self.svc.intake_request(
            {
                "request_id": "REQ-DUP",
                "player": self.base_player,
                "candidates": [self._valid_court("GL-01"), self._valid_court("GL-01")],
            }
        )
        self.assertEqual(len(report.accepted_candidates), 1)
        self.assertEqual(len(report.rejected_candidates), 1)
        self.assertEqual(
            report.rejected_candidates[0].reason_code,
            CourtDiagnosticCode.ERR_DUPLICATE_COURT_ID.value,
        )

    def test_nonfinite_telemetry_rejected_with_reason_code(self) -> None:
        bad = self._valid_court("GL-NAN")
        bad["rebound_cor_ms"] = float("nan")
        report = self.svc.intake_request(
            {
                "request_id": "REQ-NAN",
                "player": self.base_player,
                "candidates": [bad],
            }
        )
        self.assertEqual(len(report.accepted_candidates), 0)
        self.assertEqual(
            report.rejected_candidates[0].reason_code,
            CourtDiagnosticCode.ERR_NONFINITE_TELEMETRY.value,
        )

    def test_invalid_humidity_and_wall_speed_rejected(self) -> None:
        bad_hum = self._valid_court("GL-HUM")
        bad_hum["rel_humidity_pct"] = 108.0
        bad_ws = self._valid_court("GL-WS")
        bad_ws["wall_speed_class"] = "ultra_hyper"
        report = self.svc.intake_request(
            {
                "request_id": "REQ-BAD",
                "player": self.base_player,
                "candidates": [bad_hum, bad_ws],
            }
        )
        codes = [r.reason_code for r in report.rejected_candidates]
        self.assertEqual(
            codes,
            [
                CourtDiagnosticCode.ERR_INVALID_HUMIDITY_PCT.value,
                CourtDiagnosticCode.ERR_INVALID_WALL_SPEED.value,
            ],
        )

    def test_cold_hall_penalizes_double_yellow_dot_affinity(self) -> None:
        warm_ctx = self.svc.prepare_player_context("R1", self.base_player)
        cold_payload = dict(self.base_player, warm_up_temp_c=15.0)
        cold_ctx = self.svc.prepare_player_context("R2", cold_payload)
        warm_cand, _ = self.svc.validate_candidate(warm_ctx, self._valid_court("GL-W"))
        cold_cand, _ = self.svc.validate_candidate(cold_ctx, self._valid_court("GL-C"))
        assert warm_cand is not None and cold_cand is not None
        self.assertGreater(warm_cand.ball_dot_match, cold_cand.ball_dot_match)


if __name__ == "__main__":
    unittest.main()
