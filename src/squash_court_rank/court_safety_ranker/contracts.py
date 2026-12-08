"""Contracts for batch-invariant fine ranking, temperature scaling, and OOD rejection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SafetyRankerConfig:
    """Policy-coupled parameters controlling calibration and Helmholtz OOD gating."""

    config_hash: str
    temperature_scale: float = 1.32
    ood_energy_threshold: float = -0.85
    min_dew_margin_c: float = 1.5
    max_telemetry_l2_norm: float = 4.5
    code_version: str = "ranker-v1"

    def cache_key(self) -> str:
        return f"{self.config_hash}:{self.code_version}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "temperature_scale": self.temperature_scale,
            "ood_energy_threshold": self.ood_energy_threshold,
            "min_dew_margin_c": self.min_dew_margin_c,
            "max_telemetry_l2_norm": self.max_telemetry_l2_norm,
            "code_version": self.code_version,
        }


@dataclass(frozen=True)
class CourtSafetyScore:
    """Single-court fine-ranking score, calibrated suitability probabilities, and OOD verdict."""

    court_id: str
    wall_speed_class: str
    glass_tint_grade: str
    class_logits: tuple[float, float, float]
    calibrated_probs: tuple[float, float, float]
    helmholtz_energy: float
    fine_score: float
    ood_rejected: bool
    ood_reasons: tuple[str, ...]
    config_hash: str
    last_mop_epoch_s: float
    maint_windows: tuple[dict[str, str], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "court_id": self.court_id,
            "wall_speed_class": self.wall_speed_class,
            "glass_tint_grade": self.glass_tint_grade,
            "class_logits": list(self.class_logits),
            "calibrated_probs": list(self.calibrated_probs),
            "helmholtz_energy": self.helmholtz_energy,
            "fine_score": self.fine_score,
            "ood_rejected": self.ood_rejected,
            "ood_reasons": list(self.ood_reasons),
            "config_hash": self.config_hash,
            "last_mop_epoch_s": self.last_mop_epoch_s,
            "maint_windows": [dict(w) for w in self.maint_windows],
        }


@dataclass(frozen=True)
class RankedBatchOutput:
    """Sorted fine-ranked courts and rejected OOD records for a single request."""

    ranked_courts: tuple[CourtSafetyScore, ...]
    ood_courts: tuple[CourtSafetyScore, ...]
    config_hash: str
    cache_rebuilt: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "cache_rebuilt": self.cache_rebuilt,
            "ranked_count": len(self.ranked_courts),
            "ood_count": len(self.ood_courts),
            "ranked_courts": [c.to_dict() for c in self.ranked_courts],
            "ood_courts": [c.to_dict() for c in self.ood_courts],
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Temperature scaling calibration diagnostics before vs after scaling."""

    fitted_temperature: float
    ece_before: float
    ece_after: float
    nll_before: float
    nll_after: float

    def to_dict(self) -> dict[str, float]:
        return {
            "fitted_temperature": self.fitted_temperature,
            "ece_before": self.ece_before,
            "ece_after": self.ece_after,
            "nll_before": self.nll_before,
            "nll_after": self.nll_after,
        }
