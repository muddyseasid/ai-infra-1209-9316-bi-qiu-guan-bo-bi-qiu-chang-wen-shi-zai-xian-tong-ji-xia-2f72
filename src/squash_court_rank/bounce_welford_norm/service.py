"""Welford one-pass mean/variance normalizer preventing catastrophic cancellation and zero-div."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from typing import Any, Iterable, Mapping

from squash_court_rank.bounce_welford_norm.contracts import (
    FEATURE_KEYS,
    NormalizedCourtVector,
    WelfordFeatureStats,
    WelfordNormalizationBatch,
)


class WelfordOnlineTracker:
    """Incremental Welford accumulator with eps inside sqrt(variance + eps)."""

    def __init__(self, feature_name: str, eps: float = 1e-8) -> None:
        if eps <= 0.0 or not math.isfinite(eps):
            raise ValueError(f"eps must be finite and positive, got {eps}")
        self.feature_name = feature_name
        self.eps = float(eps)
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    @classmethod
    def from_snapshot(cls, snapshot: Mapping[str, Any], feature_name: str, eps: float = 1e-8) -> "WelfordOnlineTracker":
        tracker = cls(feature_name=feature_name, eps=eps)
        tracker.count = int(snapshot["count"])
        tracker.mean = float(snapshot["mean"])
        tracker.m2 = float(snapshot["m2"])
        if tracker.count < 0 or tracker.m2 < 0.0 or not (math.isfinite(tracker.mean) and math.isfinite(tracker.m2)):
            raise ValueError(f"Corrupt Welford snapshot for {feature_name}")
        return tracker

    def update(self, value: float) -> None:
        val = float(value)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite observation for {self.feature_name}: {val}")
        self.count += 1
        delta = val - self.mean
        self.mean += delta / self.count
        delta2 = val - self.mean
        self.m2 += delta * delta2
        if self.m2 < 0.0:
            self.m2 = 0.0

    def update_many(self, values: Iterable[float]) -> None:
        for val in values:
            self.update(val)

    @property
    def variance(self) -> float:
        if self.count < 2:
            return 0.0
        return max(0.0, self.m2 / float(self.count))

    @property
    def std_eps(self) -> float:
        return math.sqrt(self.variance + self.eps)

    def normalize_value(self, value: float, z_clip: float = 6.0) -> float:
        val = float(value)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite value for normalization: {val}")
        z = (val - self.mean) / self.std_eps
        if z_clip > 0.0:
            z = max(-z_clip, min(z_clip, z))
        return round(z, 8)

    def snapshot(self) -> WelfordFeatureStats:
        return WelfordFeatureStats(
            feature_name=self.feature_name,
            count=self.count,
            mean=self.mean,
            m2=self.m2,
            variance=self.variance,
            std_eps=self.std_eps,
            eps=self.eps,
        )


def merge_welford_stats(left: WelfordFeatureStats, right: WelfordFeatureStats) -> WelfordFeatureStats:
    """Chan's parallel Welford merge combining two disjoint court-wing statistics."""
    if left.feature_name != right.feature_name:
        raise ValueError(f"Cannot merge mismatched features: {left.feature_name} vs {right.feature_name}")
    if left.count == 0:
        return right
    if right.count == 0:
        return left
    total_n = left.count + right.count
    delta = right.mean - left.mean
    merged_mean = left.mean + delta * (right.count / float(total_n))
    merged_m2 = left.m2 + right.m2 + (delta * delta) * (left.count * right.count / float(total_n))
    merged_m2 = max(0.0, merged_m2)
    merged_var = merged_m2 / float(total_n) if total_n >= 2 else 0.0
    eps = min(left.eps, right.eps)
    return WelfordFeatureStats(
        feature_name=left.feature_name,
        count=total_n,
        mean=merged_mean,
        m2=merged_m2,
        variance=merged_var,
        std_eps=math.sqrt(merged_var + eps),
        eps=eps,
    )


def verify_welford_against_decimal(values: Iterable[float], eps: float = 1e-8) -> dict[str, float]:
    """Compare Welford mean & variance against 50-digit Decimal oracle for cancellation checks."""
    seq = [float(v) for v in values]
    if not seq:
        return {"mean_abs_err": 0.0, "var_abs_err": 0.0, "welford_var": 0.0, "decimal_var": 0.0}
    tracker = WelfordOnlineTracker("oracle_probe", eps=eps)
    tracker.update_many(seq)

    getcontext().prec = 56
    dec_vals = [Decimal(repr(v)) for v in seq]
    n_dec = Decimal(len(dec_vals))
    dec_mean = sum(dec_vals) / n_dec
    dec_var = sum((x - dec_mean) * (x - dec_mean) for x in dec_vals) / n_dec
    return {
        "mean_abs_err": abs(tracker.mean - float(dec_mean)),
        "var_abs_err": abs(tracker.variance - float(dec_var)),
        "welford_var": tracker.variance,
        "decimal_var": float(dec_var),
    }


def _extract_attr(candidate: Any, key: str) -> float:
    if isinstance(candidate, Mapping):
        if key == "dew_margin_c" and "dew_margin_c" not in candidate:
            return float(candidate["panel_temp_c"]) - float(candidate["dew_point_c"])
        return float(candidate[key])
    return float(getattr(candidate, key))


class BounceWelfordNormService:
    """Normalizes glass-wall rebound velocity & dew-point features using frozen or fitted Welford stats."""

    def __init__(self, eps: float = 1e-8, z_clip: float = 6.0) -> None:
        self.eps = float(eps)
        self.z_clip = float(z_clip)
        self._frozen_trackers: dict[str, WelfordOnlineTracker] = {}

    def load_baseline_stats(self, baseline_stats: Mapping[str, Mapping[str, Any]]) -> dict[str, WelfordFeatureStats]:
        loaded: dict[str, WelfordFeatureStats] = {}
        for key in FEATURE_KEYS:
            if key not in baseline_stats:
                raise KeyError(f"Missing baseline Welford stats for {key}")
            tracker = WelfordOnlineTracker.from_snapshot(baseline_stats[key], feature_name=key, eps=self.eps)
            self._frozen_trackers[key] = tracker
            loaded[key] = tracker.snapshot()
        return loaded

    def fit_trackers(self, candidates: Iterable[Any]) -> dict[str, WelfordOnlineTracker]:
        trackers = {key: WelfordOnlineTracker(key, eps=self.eps) for key in FEATURE_KEYS}
        for item in candidates:
            for key in FEATURE_KEYS:
                trackers[key].update(_extract_attr(item, key))
        return trackers

    def normalize_candidates(
        self,
        candidates: Iterable[Any],
        use_frozen_baseline: bool = True,
    ) -> WelfordNormalizationBatch:
        candidate_list = list(candidates)
        if use_frozen_baseline and len(self._frozen_trackers) == len(FEATURE_KEYS):
            trackers = self._frozen_trackers
            used_frozen = True
        else:
            trackers = self.fit_trackers(candidate_list)
            used_frozen = False

        stats_snapshot = {k: t.snapshot() for k, t in trackers.items()}
        zero_var = tuple(k for k, st in stats_snapshot.items() if st.variance <= 1e-12)

        vectors: list[NormalizedCourtVector] = []
        for cand in candidate_list:
            rebound_val = _extract_attr(cand, "rebound_cor_ms")
            dew_val = _extract_attr(cand, "dew_margin_c")
            hum_val = _extract_attr(cand, "rel_humidity_pct")
            fric_val = _extract_attr(cand, "surface_friction_idx")

            rz = trackers["rebound_cor_ms"].normalize_value(rebound_val, z_clip=self.z_clip)
            dz = trackers["dew_margin_c"].normalize_value(dew_val, z_clip=self.z_clip)
            hz = trackers["rel_humidity_pct"].normalize_value(hum_val, z_clip=self.z_clip)
            fz = trackers["surface_friction_idx"].normalize_value(fric_val, z_clip=self.z_clip)
            l2_norm = round(math.sqrt(rz * rz + dz * dz + hz * hz + fz * fz), 8)

            get_field = (lambda k, d=None: cand.get(k, d)) if isinstance(cand, Mapping) else (lambda k, d=None: getattr(cand, k, d))
            windows = tuple(dict(w) for w in (get_field("maint_windows", ()) or ()))

            vectors.append(
                NormalizedCourtVector(
                    court_id=str(get_field("court_id")),
                    wall_speed_class=str(get_field("wall_speed_class")),
                    glass_tint_grade=str(get_field("glass_tint_grade")),
                    rebound_z=rz,
                    dew_margin_z=dz,
                    humidity_z=hz,
                    friction_z=fz,
                    raw_dew_margin_c=dew_val,
                    raw_humidity_pct=hum_val,
                    ball_dot_match=float(get_field("ball_dot_match", 1.0)),
                    skill_alignment=float(get_field("skill_alignment", 1.0)),
                    base_relevance_logit=float(get_field("base_relevance_logit", 0.0)),
                    last_mop_epoch_s=float(get_field("last_mop_epoch_s", 0.0)),
                    maint_windows=windows,
                    telemetry_l2_norm=l2_norm,
                )
            )

        return WelfordNormalizationBatch(
            vectors=tuple(vectors),
            stats_snapshot=stats_snapshot,
            used_frozen_baseline=used_frozen,
            zero_variance_features=zero_var,
        )
