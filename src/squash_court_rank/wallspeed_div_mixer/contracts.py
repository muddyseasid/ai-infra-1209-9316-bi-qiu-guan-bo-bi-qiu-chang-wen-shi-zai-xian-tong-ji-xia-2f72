"""Data contracts for wall-speed quota conservation and sliding-window diversity scatter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DiversityMixerConfig:
    """Configuration for wall-speed quotas and sliding-window scatter penalties."""

    wall_speed_quotas: dict[str, float]
    max_slate_size: int = 6
    scatter_window_size: int = 3
    wallspeed_repeat_penalty: float = 0.28
    tint_repeat_penalty: float = 0.16

    def to_dict(self) -> dict[str, Any]:
        return {
            "wall_speed_quotas": dict(self.wall_speed_quotas),
            "max_slate_size": self.max_slate_size,
            "scatter_window_size": self.scatter_window_size,
            "wallspeed_repeat_penalty": self.wallspeed_repeat_penalty,
            "tint_repeat_penalty": self.tint_repeat_penalty,
        }


@dataclass(frozen=True)
class QuotaAllocationPlan:
    """Largest-remainder integer quota breakdown with conservation invariant."""

    total_slots: int
    raw_targets: dict[str, float]
    allocated_quotas: dict[str, int]
    remainders: dict[str, float]
    conserved_sum: int
    capacity_adjusted: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_slots": self.total_slots,
            "raw_targets": dict(self.raw_targets),
            "allocated_quotas": dict(self.allocated_quotas),
            "remainders": dict(self.remainders),
            "conserved_sum": self.conserved_sum,
            "capacity_adjusted": self.capacity_adjusted,
        }


@dataclass(frozen=True)
class MixedCourtSlot:
    """Single court slot in the diversity-scattered ranking slate."""

    rank_pos: int
    court_id: str
    wall_speed_class: str
    glass_tint_grade: str
    fine_score: float
    scatter_penalty: float
    mixed_score: float
    last_mop_epoch_s: float
    maint_windows: tuple[dict[str, str], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank_pos": self.rank_pos,
            "court_id": self.court_id,
            "wall_speed_class": self.wall_speed_class,
            "glass_tint_grade": self.glass_tint_grade,
            "fine_score": self.fine_score,
            "scatter_penalty": self.scatter_penalty,
            "mixed_score": self.mixed_score,
            "last_mop_epoch_s": self.last_mop_epoch_s,
            "maint_windows": [dict(w) for w in self.maint_windows],
        }


@dataclass(frozen=True)
class MixedSlateResult:
    """Output of wall-speed and glass-tint diversity scatter."""

    slate: tuple[MixedCourtSlot, ...]
    quota_plan: QuotaAllocationPlan
    realized_wallspeed_counts: dict[str, int]
    max_consecutive_wallspeed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "slate_count": len(self.slate),
            "quota_plan": self.quota_plan.to_dict(),
            "realized_wallspeed_counts": dict(self.realized_wallspeed_counts),
            "max_consecutive_wallspeed": self.max_consecutive_wallspeed,
            "slate": [s.to_dict() for s in self.slate],
        }
