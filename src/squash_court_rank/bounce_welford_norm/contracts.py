"""Contracts for Welford one-pass glass-wall rebound & condensation feature normalization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FEATURE_KEYS: tuple[str, ...] = (
    "rebound_cor_ms",
    "dew_margin_c",
    "rel_humidity_pct",
    "surface_friction_idx",
)


@dataclass(frozen=True)
class WelfordFeatureStats:
    """Immutable running summary statistics for one physical court telemetry feature."""

    feature_name: str
    count: int
    mean: float
    m2: float
    variance: float
    std_eps: float
    eps: float = 1e-8

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
            "variance": self.variance,
            "std_eps": self.std_eps,
            "eps": self.eps,
        }


@dataclass(frozen=True)
class NormalizedCourtVector:
    """Standardized court physical feature vector plus pass-through domain scores."""

    court_id: str
    wall_speed_class: str
    glass_tint_grade: str
    rebound_z: float
    dew_margin_z: float
    humidity_z: float
    friction_z: float
    raw_dew_margin_c: float
    raw_humidity_pct: float
    ball_dot_match: float
    skill_alignment: float
    base_relevance_logit: float
    last_mop_epoch_s: float
    maint_windows: tuple[dict[str, str], ...]
    telemetry_l2_norm: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "court_id": self.court_id,
            "wall_speed_class": self.wall_speed_class,
            "glass_tint_grade": self.glass_tint_grade,
            "rebound_z": self.rebound_z,
            "dew_margin_z": self.dew_margin_z,
            "humidity_z": self.humidity_z,
            "friction_z": self.friction_z,
            "raw_dew_margin_c": self.raw_dew_margin_c,
            "raw_humidity_pct": self.raw_humidity_pct,
            "ball_dot_match": self.ball_dot_match,
            "skill_alignment": self.skill_alignment,
            "base_relevance_logit": self.base_relevance_logit,
            "last_mop_epoch_s": self.last_mop_epoch_s,
            "maint_windows": [dict(w) for w in self.maint_windows],
            "telemetry_l2_norm": self.telemetry_l2_norm,
        }


@dataclass(frozen=True)
class WelfordNormalizationBatch:
    """Result of normalizing a set of validated glass-court candidates."""

    vectors: tuple[NormalizedCourtVector, ...]
    stats_snapshot: dict[str, WelfordFeatureStats]
    used_frozen_baseline: bool
    zero_variance_features: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": len(self.vectors),
            "used_frozen_baseline": self.used_frozen_baseline,
            "zero_variance_features": list(self.zero_variance_features),
            "stats_snapshot": {k: v.to_dict() for k, v in self.stats_snapshot.items()},
            "vectors": [v.to_dict() for v in self.vectors],
        }
