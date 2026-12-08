"""Player booking context normalization and glass-court candidate intake validator."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from typing import Any

from squash_court_rank.player_ctx_prep.contracts import (
    CourtDiagnosticCode,
    GlassCourtCandidate,
    IntakeValidationReport,
    PlayerBookingContext,
    RejectedCourtRecord,
    VALID_BALL_DOTS,
    VALID_GLASS_TINTS,
    VALID_SKILL_TIERS,
    VALID_WALL_SPEEDS,
)

_SKILL_WALL_AFFINITY: dict[str, dict[str, float]] = {
    "pro_psa": {"slow_high_grip": 0.95, "medium_tour": 0.88, "fast_slick": 0.62},
    "club_a": {"slow_high_grip": 0.88, "medium_tour": 0.92, "fast_slick": 0.74},
    "intermediate_b": {"slow_high_grip": 0.68, "medium_tour": 0.86, "fast_slick": 0.90},
    "beginner_c": {"slow_high_grip": 0.45, "medium_tour": 0.72, "fast_slick": 0.94},
}

_SKILL_DOT_AFFINITY: dict[str, dict[str, float]] = {
    "pro_psa": {"double_yellow": 1.00, "single_yellow": 0.78, "red_dot": 0.40, "blue_dot": 0.20},
    "club_a": {"double_yellow": 0.94, "single_yellow": 0.88, "red_dot": 0.56, "blue_dot": 0.30},
    "intermediate_b": {"double_yellow": 0.58, "single_yellow": 0.92, "red_dot": 0.88, "blue_dot": 0.62},
    "beginner_c": {"double_yellow": 0.28, "single_yellow": 0.62, "red_dot": 0.90, "blue_dot": 0.98},
}


def parse_utc_timestamp(raw_ts: str) -> tuple[str, float]:
    """Parse an ISO-8601 timestamp with Z or numeric offset into canonical UTC ISO and epoch seconds."""
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        raise ValueError("Empty timestamp string")
    text = raw_ts.strip()
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    canonical = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return canonical, dt.timestamp()


class PlayerCtxPrepService:
    """Validates member booking context, ball-dot speed compatibility, and court telemetry."""

    def prepare_player_context(self, request_id: str, raw_player: dict[str, Any]) -> PlayerBookingContext:
        if not isinstance(raw_player, dict):
            raise ValueError("player payload must be a mapping")
        req_id = str(request_id or "").strip()
        if not req_id:
            raise ValueError("request_id must be non-empty")
        player_id = str(raw_player.get("player_id", "")).strip()
        if not player_id:
            raise ValueError("player_id must be non-empty")
        skill_tier = str(raw_player.get("skill_tier", "")).strip()
        if skill_tier not in VALID_SKILL_TIERS:
            raise ValueError(f"Unsupported skill_tier: {skill_tier!r}")
        ball_dot = str(raw_player.get("preferred_ball_dot", "")).strip()
        if ball_dot not in VALID_BALL_DOTS:
            raise ValueError(f"Unsupported preferred_ball_dot: {ball_dot!r}")
        slot_duration_min = int(raw_player.get("slot_duration_min", 45))
        if slot_duration_min <= 0 or slot_duration_min > 240:
            raise ValueError(f"slot_duration_min out of bounds (1..240): {slot_duration_min}")
        warm_up_temp_c = float(raw_player.get("warm_up_temp_c", 21.0))
        if not math.isfinite(warm_up_temp_c) or warm_up_temp_c < 5.0 or warm_up_temp_c > 45.0:
            raise ValueError(f"Invalid warm_up_temp_c: {warm_up_temp_c}")
        canonical_slot, start_epoch = parse_utc_timestamp(str(raw_player.get("requested_slot_utc", "")))
        end_epoch = start_epoch + slot_duration_min * 60.0
        return PlayerBookingContext(
            request_id=req_id,
            player_id=player_id,
            skill_tier=skill_tier,
            preferred_ball_dot=ball_dot,
            requested_slot_utc=canonical_slot,
            slot_start_epoch_s=start_epoch,
            slot_end_epoch_s=end_epoch,
            slot_duration_min=slot_duration_min,
            warm_up_temp_c=warm_up_temp_c,
        )

    def _score_ball_dot_and_skill(
        self,
        player: PlayerBookingContext,
        wall_speed_class: str,
        ball_dot_compat: tuple[str, ...],
    ) -> tuple[float, float]:
        dot_match = 1.0 if player.preferred_ball_dot in ball_dot_compat else 0.25
        dot_affinity = _SKILL_DOT_AFFINITY[player.skill_tier][player.preferred_ball_dot]
        if player.preferred_ball_dot == "double_yellow" and player.warm_up_temp_c < 18.0:
            dot_affinity *= 0.85
        wall_affinity = _SKILL_WALL_AFFINITY[player.skill_tier][wall_speed_class]
        return round(dot_match * dot_affinity, 6), round(wall_affinity, 6)

    def validate_candidate(
        self,
        player: PlayerBookingContext,
        raw_candidate: dict[str, Any],
    ) -> tuple[GlassCourtCandidate | None, RejectedCourtRecord | None]:
        raw_id = str(raw_candidate.get("court_id", "")).strip()
        if not raw_id:
            return None, RejectedCourtRecord(
                raw_court_id="<empty>",
                reason_code=CourtDiagnosticCode.ERR_MISSING_COURT_ID.value,
                detail="court_id is empty or missing",
            )
        wall_speed = str(raw_candidate.get("wall_speed_class", "")).strip()
        if wall_speed not in VALID_WALL_SPEEDS:
            return None, RejectedCourtRecord(
                raw_court_id=raw_id,
                reason_code=CourtDiagnosticCode.ERR_INVALID_WALL_SPEED.value,
                detail=f"wall_speed_class {wall_speed!r} not in {VALID_WALL_SPEEDS}",
            )
        glass_tint = str(raw_candidate.get("glass_tint_grade", "")).strip()
        if glass_tint not in VALID_GLASS_TINTS:
            return None, RejectedCourtRecord(
                raw_court_id=raw_id,
                reason_code=CourtDiagnosticCode.ERR_INVALID_TINT_GRADE.value,
                detail=f"glass_tint_grade {glass_tint!r} not in {VALID_GLASS_TINTS}",
            )
        raw_dots = raw_candidate.get("ball_dot_compat") or []
        if not isinstance(raw_dots, list) or not raw_dots:
            return None, RejectedCourtRecord(
                raw_court_id=raw_id,
                reason_code=CourtDiagnosticCode.ERR_INVALID_BALL_DOT.value,
                detail="ball_dot_compat must be a non-empty list",
            )
        clean_dots: list[str] = []
        for dot in raw_dots:
            dot_str = str(dot).strip()
            if dot_str not in VALID_BALL_DOTS:
                return None, RejectedCourtRecord(
                    raw_court_id=raw_id,
                    reason_code=CourtDiagnosticCode.ERR_INVALID_BALL_DOT.value,
                    detail=f"Invalid ball dot {dot_str!r}",
                )
            if dot_str not in clean_dots:
                clean_dots.append(dot_str)

        numeric_fields = (
            "rebound_cor_ms",
            "panel_temp_c",
            "dew_point_c",
            "rel_humidity_pct",
            "surface_friction_idx",
            "base_relevance_logit",
        )
        parsed_nums: dict[str, float] = {}
        for field_name in numeric_fields:
            try:
                val = float(raw_candidate[field_name])
            except (KeyError, TypeError, ValueError):
                return None, RejectedCourtRecord(
                    raw_court_id=raw_id,
                    reason_code=CourtDiagnosticCode.ERR_NONFINITE_TELEMETRY.value,
                    detail=f"Missing or non-numeric telemetry field {field_name}",
                )
            if not math.isfinite(val):
                return None, RejectedCourtRecord(
                    raw_court_id=raw_id,
                    reason_code=CourtDiagnosticCode.ERR_NONFINITE_TELEMETRY.value,
                    detail=f"Non-finite telemetry value for {field_name}: {val}",
                )
            parsed_nums[field_name] = val

        if parsed_nums["rel_humidity_pct"] < 0.0 or parsed_nums["rel_humidity_pct"] > 100.0:
            return None, RejectedCourtRecord(
                raw_court_id=raw_id,
                reason_code=CourtDiagnosticCode.ERR_INVALID_HUMIDITY_PCT.value,
                detail=f"rel_humidity_pct out of [0, 100]: {parsed_nums['rel_humidity_pct']}",
            )
        if parsed_nums["surface_friction_idx"] <= 0.0 or parsed_nums["surface_friction_idx"] > 2.0:
            return None, RejectedCourtRecord(
                raw_court_id=raw_id,
                reason_code=CourtDiagnosticCode.ERR_INVALID_FRICTION_IDX.value,
                detail=f"surface_friction_idx out of (0, 2]: {parsed_nums['surface_friction_idx']}",
            )

        try:
            mop_iso, mop_epoch = parse_utc_timestamp(str(raw_candidate.get("last_mop_utc", "")))
        except ValueError as exc:
            return None, RejectedCourtRecord(
                raw_court_id=raw_id,
                reason_code=CourtDiagnosticCode.ERR_INVALID_UTC_TIMESTAMP.value,
                detail=f"Invalid last_mop_utc: {exc}",
            )

        clean_windows: list[dict[str, str]] = []
        for win in raw_candidate.get("maint_windows") or []:
            if not isinstance(win, dict):
                return None, RejectedCourtRecord(
                    raw_court_id=raw_id,
                    reason_code=CourtDiagnosticCode.ERR_INVALID_UTC_TIMESTAMP.value,
                    detail="maint_window entry must be an object",
                )
            try:
                s_iso, s_ep = parse_utc_timestamp(str(win.get("start_utc", "")))
                e_iso, e_ep = parse_utc_timestamp(str(win.get("end_utc", "")))
            except ValueError as exc:
                return None, RejectedCourtRecord(
                    raw_court_id=raw_id,
                    reason_code=CourtDiagnosticCode.ERR_INVALID_UTC_TIMESTAMP.value,
                    detail=f"Invalid maint_window UTC: {exc}",
                )
            if e_ep < s_ep:
                return None, RejectedCourtRecord(
                    raw_court_id=raw_id,
                    reason_code=CourtDiagnosticCode.ERR_INVALID_UTC_TIMESTAMP.value,
                    detail=f"maint_window end_utc {e_iso} precedes start_utc {s_iso}",
                )
            clean_windows.append(
                {
                    "window_id": str(win.get("window_id", f"{raw_id}-MW")),
                    "start_utc": s_iso,
                    "end_utc": e_iso,
                    "reason": str(win.get("reason", "scheduled_dehumid")),
                }
            )

        dew_margin = round(parsed_nums["panel_temp_c"] - parsed_nums["dew_point_c"], 6)
        dot_match, skill_align = self._score_ball_dot_and_skill(
            player, wall_speed, tuple(clean_dots)
        )
        candidate = GlassCourtCandidate(
            court_id=raw_id,
            court_wing=str(raw_candidate.get("court_wing", "main_hall")).strip() or "main_hall",
            wall_speed_class=wall_speed,
            glass_tint_grade=glass_tint,
            ball_dot_compat=tuple(clean_dots),
            rebound_cor_ms=parsed_nums["rebound_cor_ms"],
            panel_temp_c=parsed_nums["panel_temp_c"],
            dew_point_c=parsed_nums["dew_point_c"],
            dew_margin_c=dew_margin,
            rel_humidity_pct=parsed_nums["rel_humidity_pct"],
            surface_friction_idx=parsed_nums["surface_friction_idx"],
            base_relevance_logit=parsed_nums["base_relevance_logit"],
            last_mop_utc=mop_iso,
            last_mop_epoch_s=mop_epoch,
            ball_dot_match=dot_match,
            skill_alignment=skill_align,
            maint_windows=tuple(clean_windows),
        )
        return candidate, None

    def intake_request(self, payload: dict[str, Any]) -> IntakeValidationReport:
        if not isinstance(payload, dict):
            raise ValueError("Request payload must be a JSON object")
        request_id = str(payload.get("request_id", "REQ-ANON")).strip() or "REQ-ANON"
        player_ctx = self.prepare_player_context(request_id, payload.get("player") or {})
        raw_candidates = payload.get("candidates")
        if not isinstance(raw_candidates, list):
            raise ValueError("candidates must be a list")

        accepted: list[GlassCourtCandidate] = []
        rejected: list[RejectedCourtRecord] = []
        seen_ids: set[str] = set()
        for raw_item in raw_candidates:
            if not isinstance(raw_item, dict):
                rejected.append(
                    RejectedCourtRecord(
                        raw_court_id="<non-object>",
                        reason_code=CourtDiagnosticCode.ERR_NONFINITE_TELEMETRY.value,
                        detail="Candidate entry is not a JSON object",
                    )
                )
                continue
            candidate, rejection = self.validate_candidate(player_ctx, raw_item)
            if rejection is not None:
                rejected.append(rejection)
                continue
            assert candidate is not None
            if candidate.court_id in seen_ids:
                rejected.append(
                    RejectedCourtRecord(
                        raw_court_id=candidate.court_id,
                        reason_code=CourtDiagnosticCode.ERR_DUPLICATE_COURT_ID.value,
                        detail=f"Duplicate court_id {candidate.court_id!r} dropped deterministically",
                    )
                )
                continue
            seen_ids.add(candidate.court_id)
            accepted.append(candidate)

        fp_body = json.dumps(
            {
                "player": player_ctx.to_dict(),
                "accepted": [c.to_dict() for c in accepted],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        fingerprint = hashlib.sha256(fp_body.encode("utf-8")).hexdigest()
        return IntakeValidationReport(
            player_context=player_ctx,
            accepted_candidates=tuple(accepted),
            rejected_candidates=tuple(rejected),
            context_fingerprint=fingerprint,
        )
