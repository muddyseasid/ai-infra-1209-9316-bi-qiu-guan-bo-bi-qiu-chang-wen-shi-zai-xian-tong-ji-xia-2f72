"""Offline evaluator computing NDCG@k, ILD diversity, quota error, and window compliance."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from squash_court_rank.squash_eval_suite.contracts import QueryEvalMetrics, SuiteEvalReport


def _to_epoch(ts: str) -> float:
    dt = datetime.fromisoformat(ts.strip())
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.timestamp()


def _half_open_overlap(a0: float, a1: float, b0: float, b1: float) -> bool:
    if a1 <= a0 or b1 <= b0:
        return False
    return a0 < b1 and b0 < a1


def compute_ndcg_at_k(
    ranked_court_ids: Sequence[str],
    relevance_grades: Mapping[str, float],
    k: int,
) -> tuple[float, bool]:
    """Compute NDCG@k using (2^rel - 1)/log2(rank+1); handles empty relevance safely."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    positives = [float(v) for v in relevance_grades.values() if float(v) > 0.0]
    if not positives:
        return 0.0, True
    ideal_sorted = sorted(positives, reverse=True)[:k]
    idcg = sum((2.0 ** rel - 1.0) / math.log2(idx + 2) for idx, rel in enumerate(ideal_sorted))
    if idcg <= 0.0:
        return 0.0, True

    dcg = 0.0
    seen: set[str] = set()
    for idx, cid in enumerate(ranked_court_ids[:k]):
        if cid in seen:
            continue
        seen.add(cid)
        rel = max(0.0, float(relevance_grades.get(cid, 0.0)))
        if rel > 0.0:
            dcg += (2.0 ** rel - 1.0) / math.log2(idx + 2)
    return round(dcg / idcg, 8), False


def compute_ild(slate: Sequence[Mapping[str, Any]], k: int | None = None) -> float:
    """Compute Intra-List Diversity over wall_speed_class (0.65) and glass_tint_grade (0.35)."""
    items = list(slate[:k]) if k is not None else list(slate)
    n = len(items)
    if n < 2:
        return 0.0
    pair_sum = 0.0
    pairs = 0
    for i in range(n):
        ws_i = str(items[i].get("wall_speed_class", ""))
        tint_i = str(items[i].get("glass_tint_grade", ""))
        for j in range(i + 1, n):
            ws_j = str(items[j].get("wall_speed_class", ""))
            tint_j = str(items[j].get("glass_tint_grade", ""))
            dist = (0.65 if ws_i != ws_j else 0.0) + (0.35 if tint_i != tint_j else 0.0)
            pair_sum += dist
            pairs += 1
    return round(pair_sum / float(pairs), 8)


def compute_max_consecutive_wallspeed(slate: Sequence[Mapping[str, Any]]) -> int:
    """Compute maximum consecutive run length of identical wall_speed_class in a slate."""
    max_run = 0
    cur_run = 0
    prev_ws = None
    for row in slate:
        ws = str(row.get("wall_speed_class", ""))
        if ws == prev_ws:
            cur_run += 1
        else:
            cur_run = 1
            prev_ws = ws
        if cur_run > max_run:
            max_run = cur_run
    return max_run


def compute_window_compliance_rate(
    slate: Sequence[Mapping[str, Any]],
    requested_slot_utc: str,
    slot_duration_min: int,
) -> float:
    """Compute fraction of courts in slate whose booking slot avoids all [start, end) windows."""
    if not slate:
        return 1.0
    req_start = _to_epoch(requested_slot_utc)
    req_end = req_start + float(slot_duration_min) * 60.0
    compliant = 0
    for item in slate:
        windows = item.get("maint_windows") or []
        overlaps = any(
            _half_open_overlap(
                req_start,
                req_end,
                _to_epoch(str(w["start_utc"])),
                _to_epoch(str(w["end_utc"])),
            )
            for w in windows
        )
        if not overlaps:
            compliant += 1
    return round(compliant / float(len(slate)), 8)


def compute_quota_l1_error(
    slate: Sequence[Mapping[str, Any]],
    target_quotas: Mapping[str, int],
) -> float:
    """Compute normalized L1 error between realized wall-speed counts and target integer quotas."""
    total_target = sum(max(0, int(v)) for v in target_quotas.values())
    if total_target <= 0:
        return 0.0
    realized: dict[str, int] = {}
    for row in slate:
        ws = str(row.get("wall_speed_class", ""))
        realized[ws] = realized.get(ws, 0) + 1
    cats = set(target_quotas.keys()) | set(realized.keys())
    l1 = sum(abs(realized.get(c, 0) - int(target_quotas.get(c, 0))) for c in cats)
    return round(l1 / float(total_target), 8)


class SquashEvalSuiteService:
    """Evaluates baseline vs reranked slates across NDCG@k, ILD, and maintenance compliance."""

    def evaluate_case(self, case: Mapping[str, Any], default_k: int = 4) -> QueryEvalMetrics:
        query_id = str(case.get("query_id", "Q-ANON"))
        k = int(case.get("k", default_k))
        slot_utc = str(case.get("requested_slot_utc", "2026-12-07T14:00:00Z"))
        duration = int(case.get("slot_duration_min", 45))
        relevance = {str(c): float(g) for c, g in (case.get("relevance_grades") or {}).items()}
        target_quotas = {str(c): int(q) for c, q in (case.get("target_quotas") or {}).items()}
        baseline = list(case.get("baseline_slate") or [])
        reranked = list(case.get("reranked_slate") or [])

        base_ids = [str(r.get("court_id", "")) for r in baseline]
        rerank_ids = [str(r.get("court_id", "")) for r in reranked]
        base_ndcg, base_empty = compute_ndcg_at_k(base_ids, relevance, k)
        rerank_ndcg, rerank_empty = compute_ndcg_at_k(rerank_ids, relevance, k)

        return QueryEvalMetrics(
            query_id=query_id,
            k=k,
            empty_relevance=(base_empty or rerank_empty),
            baseline_ndcg=base_ndcg,
            reranked_ndcg=rerank_ndcg,
            baseline_ild=compute_ild(baseline, k),
            reranked_ild=compute_ild(reranked, k),
            baseline_window_compliance=compute_window_compliance_rate(baseline, slot_utc, duration),
            reranked_window_compliance=compute_window_compliance_rate(reranked, slot_utc, duration),
            baseline_max_run=compute_max_consecutive_wallspeed(baseline[:k]),
            reranked_max_run=compute_max_consecutive_wallspeed(reranked[:k]),
            quota_l1_error=compute_quota_l1_error(reranked[:k], target_quotas),
        )

    def evaluate_suite(self, bench_payload: Mapping[str, Any]) -> SuiteEvalReport:
        suite_id = str(bench_payload.get("suite_id", "squash-eval-suite"))
        default_k = int(bench_payload.get("k", 4))
        cases = list(bench_payload.get("cases") or [])
        metrics = [self.evaluate_case(c, default_k=default_k) for c in cases]
        non_empty = [m for m in metrics if not m.empty_relevance]
        empty_count = len(metrics) - len(non_empty)

        def avg(vals: Sequence[float]) -> float:
            return round(sum(vals) / float(len(vals)), 8) if vals else 0.0

        mean_base_ndcg = avg([m.baseline_ndcg for m in non_empty])
        mean_rerank_ndcg = avg([m.reranked_ndcg for m in non_empty])
        mean_base_ild = avg([m.baseline_ild for m in metrics])
        mean_rerank_ild = avg([m.reranked_ild for m in metrics])
        mean_base_comp = avg([m.baseline_window_compliance for m in metrics])
        mean_rerank_comp = avg([m.reranked_window_compliance for m in metrics])

        return SuiteEvalReport(
            suite_id=suite_id,
            total_queries=len(metrics),
            scored_ndcg_queries=len(non_empty),
            empty_relevance_queries=empty_count,
            mean_baseline_ndcg=mean_base_ndcg,
            mean_reranked_ndcg=mean_rerank_ndcg,
            mean_baseline_ild=mean_base_ild,
            mean_reranked_ild=mean_rerank_ild,
            mean_baseline_compliance=mean_base_comp,
            mean_reranked_compliance=mean_rerank_comp,
            ild_lift=round(mean_rerank_ild - mean_base_ild, 8),
            compliance_lift=round(mean_rerank_comp - mean_base_comp, 8),
            query_metrics=tuple(metrics),
        )
