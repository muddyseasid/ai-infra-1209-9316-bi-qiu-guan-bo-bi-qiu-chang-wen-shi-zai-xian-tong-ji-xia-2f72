"""Data contracts for squash player booking context and glass-court intake."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

VALID_SKILL_TIERS: tuple[str, ...] = ("pro_psa", "club_a", "intermediate_b", "beginner_c")
VALID_BALL_DOTS: tuple[str, ...] = ("double_yellow", "single_yellow", "red_dot", "blue_dot")
VALID_WALL_SPEEDS: tuple[str, ...] = ("slow_high_grip", "medium_tour", "fast_slick")
VALID_GLASS_TINTS: tuple[str, ...] = ("clear_anti_glare", "frosted_privacy", "cobalt_broadcast")


class CourtDiagnosticCode(str, Enum):
    """Structured diagnostic codes for candidate intake validation."""

    OK = "OK"
    ERR_MISSING_COURT_ID = "ERR_MISSING_COURT_ID"
    ERR_INVALID_WALL_SPEED = "ERR_INVALID_WALL_SPEED"
    ERR_INVALID_TINT_GRADE = "ERR_INVALID_TINT_GRADE"
    ERR_NONFINITE_TELEMETRY = "ERR_NONFINITE_TELEMETRY"
    ERR_INVALID_HUMIDITY_PCT = "ERR_INVALID_HUMIDITY_PCT"
    ERR_INVALID_FRICTION_IDX = "ERR_INVALID_FRICTION_IDX"
    ERR_INVALID_UTC_TIMESTAMP = "ERR_INVALID_UTC_TIMESTAMP"
    ERR_DUPLICATE_COURT_ID = "ERR_DUPLICATE_COURT_ID"
    ERR_INVALID_BALL_DOT = "ERR_INVALID_BALL_DOT"


@dataclass(frozen=True)
class PlayerBookingContext:
    """Validated squash club member booking context normalized to UTC."""

    request_id: str
    player_id: str
    skill_tier: str
    preferred_ball_dot: str
    requested_slot_utc: str
    slot_start_epoch_s: float
    slot_end_epoch_s: float
    slot_duration_min: int
    warm_up_temp_c: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "player_id": self.player_id,
            "skill_tier": self.skill_tier,
            "preferred_ball_dot": self.preferred_ball_dot,
            "requested_slot_utc": self.requested_slot_utc,
            "slot_start_epoch_s": self.slot_start_epoch_s,
            "slot_end_epoch_s": self.slot_end_epoch_s,
            "slot_duration_min": self.slot_duration_min,
            "warm_up_temp_c": self.warm_up_temp_c,
        }


@dataclass(frozen=True)
class GlassCourtCandidate:
    """Validated glass-wall squash court candidate with physical telemetry."""

    court_id: str
    court_wing: str
    wall_speed_class: str
    glass_tint_grade: str
    ball_dot_compat: tuple[str, ...]
    rebound_cor_ms: float
    panel_temp_c: float
    dew_point_c: float
    dew_margin_c: float
    rel_humidity_pct: float
    surface_friction_idx: float
    base_relevance_logit: float
    last_mop_utc: str
    last_mop_epoch_s: float
    ball_dot_match: float
    skill_alignment: float
    maint_windows: tuple[dict[str, str], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "court_id": self.court_id,
            "court_wing": self.court_wing,
            "wall_speed_class": self.wall_speed_class,
            "glass_tint_grade": self.glass_tint_grade,
            "ball_dot_compat": list(self.ball_dot_compat),
            "rebound_cor_ms": self.rebound_cor_ms,
            "panel_temp_c": self.panel_temp_c,
            "dew_point_c": self.dew_point_c,
            "dew_margin_c": self.dew_margin_c,
            "rel_humidity_pct": self.rel_humidity_pct,
            "surface_friction_idx": self.surface_friction_idx,
            "base_relevance_logit": self.base_relevance_logit,
            "last_mop_utc": self.last_mop_utc,
            "last_mop_epoch_s": self.last_mop_epoch_s,
            "ball_dot_match": self.ball_dot_match,
            "skill_alignment": self.skill_alignment,
            "maint_windows": [dict(w) for w in self.maint_windows],
        }


@dataclass(frozen=True)
class RejectedCourtRecord:
    """Rejected court candidate with explicit intake diagnostic code."""

    raw_court_id: str
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "raw_court_id": self.raw_court_id,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class IntakeValidationReport:
    """Output of player context and court candidate intake validation."""

    player_context: PlayerBookingContext
    accepted_candidates: tuple[GlassCourtCandidate, ...]
    rejected_candidates: tuple[RejectedCourtRecord, ...]
    context_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "player_context": self.player_context.to_dict(),
            "accepted_count": len(self.accepted_candidates),
            "rejected_count": len(self.rejected_candidates),
            "accepted_candidates": [c.to_dict() for c in self.accepted_candidates],
            "rejected_candidates": [r.to_dict() for r in self.rejected_candidates],
            "context_fingerprint": self.context_fingerprint,
        }
