"""Batch-invariant court fine ranker with shifted Softmax, ECE calibration, and Helmholtz OOD."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from typing import Any, Iterable, Mapping, Sequence

from squash_court_rank.court_safety_ranker.contracts import (
    CalibrationReport,
    CourtSafetyScore,
    RankedBatchOutput,
    SafetyRankerConfig,
)

DEFAULT_WEIGHTS: dict[str, float] = {
    "rebound_z": 0.42,
    "dew_margin_z": 0.55,
    "humidity_z": -0.34,
    "friction_z": 0.31,
    "ball_dot_match": 0.85,
    "skill_alignment": 0.62,
    "base_logit_scale": 0.38,
}


def stable_logsumexp(logits: Sequence[float], valid_mask: Sequence[bool] | None = None) -> float:
    """Compute log(sum(exp(x_i))) safely using max-shift; returns -inf if all masked."""
    if not logits:
        return float("-inf")
    if valid_mask is None:
        active = [float(x) for x in logits if math.isfinite(float(x))]
    else:
        if len(valid_mask) != len(logits):
            raise ValueError("valid_mask length must match logits length")
        active = [float(x) for x, m in zip(logits, valid_mask) if m and math.isfinite(float(x))]
    if not active:
        return float("-inf")
    m_val = max(active)
    sum_exp = sum(math.exp(x - m_val) for x in active)
    return m_val + math.log(sum_exp)


def stable_softmax(
    logits: Sequence[float],
    temperature: float = 1.0,
    valid_mask: Sequence[bool] | None = None,
) -> tuple[float, ...]:
    """Compute numerically stable temperature-scaled Softmax supporting +-500 logits and masks."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be positive and finite, got {temperature}")
    if not logits:
        return ()
    if valid_mask is not None and len(valid_mask) != len(logits):
        raise ValueError("valid_mask length must match logits length")
    flags = [True] * len(logits) if valid_mask is None else list(valid_mask)
    scaled: list[float | None] = []
    finite_vals: list[float] = []
    for raw, keep in zip(logits, flags):
        val = float(raw)
        if not keep or math.isinf(val) and val < 0:
            scaled.append(None)
        elif not math.isfinite(val):
            raise ValueError(f"Unexpected non-finite active logit: {val}")
        else:
            s_val = val / temperature
            scaled.append(s_val)
            finite_vals.append(s_val)
    if not finite_vals:
        return tuple(0.0 for _ in logits)
    m_val = max(finite_vals)
    exps = [0.0 if item is None else math.exp(item - m_val) for item in scaled]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        return tuple(0.0 for _ in logits)
    return tuple(v / denom for v in exps)


def decimal_softmax_oracle(logits: Sequence[float], temperature: float = 1.0) -> tuple[float, ...]:
    """50-digit Decimal Softmax oracle used to verify extreme-logit numerical fidelity."""
    if not logits:
        return ()
    getcontext().prec = 60
    t_dec = Decimal(repr(float(temperature)))
    scaled = [Decimal(repr(float(x))) / t_dec for x in logits]
    m_dec = max(scaled)
    exps = [(x - m_dec).exp() for x in scaled]
    denom = sum(exps)
    return tuple(float(e / denom) for e in exps)


def helmholtz_free_energy(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Helmholtz free energy E(x) = -T * logsumexp(logits / T); higher indicates OOD uncertainty."""
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be positive and finite, got {temperature}")
    scaled = [float(x) / temperature for x in logits]
    lse = stable_logsumexp(scaled)
    if math.isinf(lse) and lse < 0:
        return float("inf")
    return -temperature * lse


def compute_ece(probs_and_labels: Sequence[tuple[Sequence[float], int]], num_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over multi-class predicted confidences."""
    if not probs_and_labels:
        return 0.0
    bins: list[list[tuple[float, float]]] = [[] for _ in range(num_bins)]
    n_total = len(probs_and_labels)
    for probs, label in probs_and_labels:
        if not probs:
            continue
        pred_cls = max(range(len(probs)), key=lambda idx: probs[idx])
        conf = float(probs[pred_cls])
        acc = 1.0 if pred_cls == label else 0.0
        b_idx = min(num_bins - 1, max(0, int(conf * num_bins)))
        bins[b_idx].append((conf, acc))
    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(c for c, _ in bucket) / len(bucket)
        avg_acc = sum(a for _, a in bucket) / len(bucket)
        ece += (len(bucket) / float(n_total)) * abs(avg_acc - avg_conf)
    return round(ece, 8)


def _extract(vec: Any, name: str, default: Any = 0.0) -> Any:
    if isinstance(vec, Mapping):
        return vec.get(name, default)
    return getattr(vec, name, default)


class CourtSafetyRankerService:
    """Batch-invariant fine ranker with temperature scaling, Helmholtz OOD gating, and config cache."""

    def __init__(
        self,
        config: SafetyRankerConfig | None = None,
        weights: Mapping[str, float] | None = None,
    ) -> None:
        self._config = config or SafetyRankerConfig(config_hash="seed-default")
        self._weights = dict(DEFAULT_WEIGHTS)
        if weights:
            self._weights.update({k: float(v) for k, v in weights.items()})
        self._compiled_cache: dict[str, dict[str, Any]] = {}
        self._rebuild_count = 0
        self._ensure_compiled()

    @property
    def active_config(self) -> SafetyRankerConfig:
        return self._config

    @property
    def cache_rebuild_count(self) -> int:
        return self._rebuild_count

    def _ensure_compiled(self) -> bool:
        key = self._config.cache_key()
        if key in self._compiled_cache:
            return False
        self._compiled_cache.clear()
        self._compiled_cache[key] = {
            "config_hash": self._config.config_hash,
            "inv_temp": 1.0 / self._config.temperature_scale,
            "weights": dict(self._weights),
        }
        self._rebuild_count += 1
        return True

    def invalidate_for_config(self, new_config: SafetyRankerConfig) -> None:
        """Invalidate cached ranker state whenever upstream policy config_hash changes."""
        if new_config.cache_key() != self._config.cache_key():
            self._compiled_cache.clear()
        self._config = new_config
        self._ensure_compiled()

    def fit_temperature_scaler(self, probes: Sequence[Mapping[str, Any]]) -> CalibrationReport:
        """Grid-refine temperature T > 0 on calibration probes to minimize NLL and reduce ECE."""
        if not probes:
            return CalibrationReport(
                fitted_temperature=self._config.temperature_scale,
                ece_before=0.0,
                ece_after=0.0,
                nll_before=0.0,
                nll_after=0.0,
            )

        def eval_nll_ece(temp: float) -> tuple[float, float]:
            nll_sum = 0.0
            pairs: list[tuple[Sequence[float], int]] = []
            for probe in probes:
                logits = [float(x) for x in probe["logits"]]
                label = int(probe["label"])
                probs = stable_softmax(logits, temperature=temp)
                p_true = max(1e-12, probs[label])
                nll_sum -= math.log(p_true)
                pairs.append((probs, label))
            return nll_sum / len(probes), compute_ece(pairs)

        nll_before, ece_before = eval_nll_ece(1.0)
        best_t = 1.0
        best_nll = nll_before
        for step in range(25, 601, 5):
            t_cand = step / 100.0
            cand_nll, _ = eval_nll_ece(t_cand)
            if cand_nll < best_nll:
                best_nll = cand_nll
                best_t = t_cand
        # Fine local search around best_t
        low = max(0.20, best_t - 0.05)
        high = best_t + 0.05
        for sub in range(0, 101):
            t_cand = low + (high - low) * (sub / 100.0)
            cand_nll, _ = eval_nll_ece(t_cand)
            if cand_nll < best_nll:
                best_nll = cand_nll
                best_t = t_cand
        nll_after, ece_after = eval_nll_ece(best_t)
        return CalibrationReport(
            fitted_temperature=round(best_t, 4),
            ece_before=ece_before,
            ece_after=ece_after,
            nll_before=round(nll_before, 8),
            nll_after=round(nll_after, 8),
        )

    def _build_class_logits(self, vec: Any) -> tuple[float, float, float]:
        w = self._weights
        rebound_z = float(_extract(vec, "rebound_z"))
        dew_z = float(_extract(vec, "dew_margin_z"))
        hum_z = float(_extract(vec, "humidity_z"))
        fric_z = float(_extract(vec, "friction_z"))
        dot_match = float(_extract(vec, "ball_dot_match", 1.0))
        skill_align = float(_extract(vec, "skill_alignment", 1.0))
        base_logit = float(_extract(vec, "base_relevance_logit", 0.0))

        # Clamp extreme upstream base logits in linear head while still testing shifted Softmax at +-500
        optimal_logit = (
            w["base_logit_scale"] * base_logit
            + w["rebound_z"] * rebound_z
            + w["dew_margin_z"] * dew_z
            + w["humidity_z"] * hum_z
            + w["friction_z"] * fric_z
            + w["ball_dot_match"] * dot_match
            + w["skill_alignment"] * skill_align
        )
        marginal_logit = 0.25 * base_logit - 0.35 * dew_z + 0.45 * hum_z
        unsafe_slip_logit = -0.85 * dew_z + 0.70 * hum_z - 0.65 * fric_z - 0.20 * dot_match
        return (round(optimal_logit, 8), round(marginal_logit, 8), round(unsafe_slip_logit, 8))

    def score_single_court(self, vec: Any) -> CourtSafetyScore:
        """Score a single normalized court vector without consulting any batch siblings."""
        self._ensure_compiled()
        class_logits = self._build_class_logits(vec)
        temp = self._config.temperature_scale
        probs = stable_softmax(class_logits, temperature=temp)
        energy = helmholtz_free_energy(class_logits, temperature=temp)

        raw_dew = float(_extract(vec, "raw_dew_margin_c", 5.0))
        l2_norm = float(_extract(vec, "telemetry_l2_norm", 0.0))
        base_logit = float(_extract(vec, "base_relevance_logit", 0.0))

        ood_reasons: list[str] = []
        if energy > self._config.ood_energy_threshold:
            ood_reasons.append(
                f"OOD_ENERGY_EXCEEDED({energy:.3f}>{self._config.ood_energy_threshold:.3f})"
            )
        if raw_dew < self._config.min_dew_margin_c:
            ood_reasons.append(
                f"OOD_CONDENSATION_RISK(dew_margin={raw_dew:.2f}C<{self._config.min_dew_margin_c:.2f}C)"
            )
        if l2_norm > self._config.max_telemetry_l2_norm:
            ood_reasons.append(
                f"OOD_TELEMETRY_SPIKE(l2={l2_norm:.2f}>{self._config.max_telemetry_l2_norm:.2f})"
            )
        if abs(base_logit) >= 100.0:
            ood_reasons.append(f"OOD_EXTREME_LOGIT_SPIKE(base_logit={base_logit:.1f})")

        # Fine score favors optimal-play calibrated probability minus unsafe slip probability
        fine_score = round(probs[0] - 0.55 * probs[2] + 0.10 * float(_extract(vec, "ball_dot_match", 1.0)), 8)
        windows = tuple(dict(w) for w in (_extract(vec, "maint_windows", ()) or ()))

        return CourtSafetyScore(
            court_id=str(_extract(vec, "court_id")),
            wall_speed_class=str(_extract(vec, "wall_speed_class")),
            glass_tint_grade=str(_extract(vec, "glass_tint_grade")),
            class_logits=class_logits,
            calibrated_probs=tuple(round(p, 8) for p in probs),
            helmholtz_energy=round(energy, 8),
            fine_score=fine_score,
            ood_rejected=bool(ood_reasons),
            ood_reasons=tuple(ood_reasons),
            config_hash=self._config.config_hash,
            last_mop_epoch_s=float(_extract(vec, "last_mop_epoch_s", 0.0)),
            maint_windows=windows,
        )

    def rank_candidates(self, vectors: Iterable[Any]) -> RankedBatchOutput:
        """Rank a request's candidates with strict single-sample invariance."""
        rebuilt = self._ensure_compiled()
        scored = [self.score_single_court(vec) for vec in vectors]
        eligible = [s for s in scored if not s.ood_rejected]
        ood = [s for s in scored if s.ood_rejected]
        eligible.sort(key=lambda item: (-item.fine_score, item.court_id))
        ood.sort(key=lambda item: item.court_id)
        return RankedBatchOutput(
            ranked_courts=tuple(eligible),
            ood_courts=tuple(ood),
            config_hash=self._config.config_hash,
            cache_rebuilt=rebuilt,
        )

    def score_padded_batch(
        self,
        padded_vectors: Sequence[Sequence[Any | None]],
        valid_mask: Sequence[Sequence[bool]],
    ) -> list[list[CourtSafetyScore | None]]:
        """Score a dynamically padded batch of requests identically to batch=1 execution."""
        if len(padded_vectors) != len(valid_mask):
            raise ValueError("padded_vectors and valid_mask batch lengths must match")
        self._ensure_compiled()
        results: list[list[CourtSafetyScore | None]] = []
        for row_vecs, row_mask in zip(padded_vectors, valid_mask):
            if len(row_vecs) != len(row_mask):
                raise ValueError("Row length mismatch between padded_vectors and valid_mask")
            row_out: list[CourtSafetyScore | None] = []
            for vec, is_valid in zip(row_vecs, row_mask):
                if not is_valid or vec is None:
                    row_out.append(None)
                else:
                    row_out.append(self.score_single_court(vec))
            results.append(row_out)
        return results
