"""Contracts for half-open UTC dehumidification maintenance exclusion and freshness reranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DehumidWindowSpec:
    """Half-open UTC maintenance window [start_utc, end_utc)."""

    window_id: str
    court_wing: str
    start_utc: str
    end_utc: str
    reason: str = "dehumidification"

    def to_dict(self) -> dict[str, str]:
        return {
            "window_id": self.window_id,
            "court_wing": self.court_wing,
            "start_utc": self.start_utc,
            "end_utc": self.end_utc,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class DehumidPolicyConfig:
    """Policy configuration governing maintenance exclusion and wipe-freshness decay."""

    config_hash: str
    freshness_decay_per_hour: float = 0.085
    global_dehumid_windows: tuple[DehumidWindowSpec, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "freshness_decay_per_hour": self.freshness_decay_per_hour,
            "global_dehumid_windows": [w.to_dict() for w in self.global_dehumid_windows],
        }


@dataclass(frozen=True)
class ExcludedMaintCourt:
    """Court excluded because its booking slot overlaps a half-open [start, end) window."""

    court_id: str
    window_id: str
    window_start_utc: str
    window_end_utc: str
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "court_id": self.court_id,
            "window_id": self.window_id,
            "window_start_utc": self.window_start_utc,
            "window_end_utc": self.window_end_utc,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class FinalCourtSlot:
    """Final ranked court slot surviving maintenance windows with freshness adjustment."""

    final_rank: int
    court_id: str
    wall_speed_class: str
    glass_tint_grade: str
    mixed_score: float
    freshness_factor: float
    final_score: float
    hours_since_mop: float
    config_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_rank": self.final_rank,
            "court_id": self.court_id,
            "wall_speed_class": self.wall_speed_class,
            "glass_tint_grade": self.glass_tint_grade,
            "mixed_score": self.mixed_score,
            "freshness_factor": self.freshness_factor,
            "final_score": self.final_score,
            "hours_since_mop": self.hours_since_mop,
            "config_hash": self.config_hash,
        }


@dataclass(frozen=True)
class DehumidRerankResult:
    """Final booking slate and maintenance-excluded courts."""

    final_slate: tuple[FinalCourtSlot, ...]
    excluded_courts: tuple[ExcludedMaintCourt, ...]
    config_hash: str
    schedule_cache_rebuilt: bool
    requested_slot_start_utc: str
    requested_slot_end_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "schedule_cache_rebuilt": self.schedule_cache_rebuilt,
            "requested_slot_start_utc": self.requested_slot_start_utc,
            "requested_slot_end_utc": self.requested_slot_end_utc,
            "final_count": len(self.final_slate),
            "excluded_count": len(self.excluded_courts),
            "final_slate": [s.to_dict() for s in self.final_slate],
            "excluded_courts": [e.to_dict() for e in self.excluded_courts],
        }
