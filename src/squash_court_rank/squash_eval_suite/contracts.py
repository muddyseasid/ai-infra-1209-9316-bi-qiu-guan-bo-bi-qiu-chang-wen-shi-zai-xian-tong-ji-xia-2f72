"""Data contracts for offline squash ranking evaluation (NDCG@k, ILD, window compliance)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class QueryEvalMetrics:
    """Per-query baseline vs reranked metrics including empty-relevance diagnostics."""

    query_id: str
    k: int
    empty_relevance: bool
    baseline_ndcg: float
    reranked_ndcg: float
    baseline_ild: float
    reranked_ild: float
    baseline_window_compliance: float
    reranked_window_compliance: float
    baseline_max_run: int
    reranked_max_run: int
    quota_l1_error: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "k": self.k,
            "empty_relevance": self.empty_relevance,
            "baseline_ndcg": self.baseline_ndcg,
            "reranked_ndcg": self.reranked_ndcg,
            "baseline_ild": self.baseline_ild,
            "reranked_ild": self.reranked_ild,
            "baseline_window_compliance": self.baseline_window_compliance,
            "reranked_window_compliance": self.reranked_window_compliance,
            "baseline_max_run": self.baseline_max_run,
            "reranked_max_run": self.reranked_max_run,
            "quota_l1_error": self.quota_l1_error,
        }


@dataclass(frozen=True)
class SuiteEvalReport:
    """Aggregated offline evaluation comparison across all benchmark queries."""

    suite_id: str
    total_queries: int
    scored_ndcg_queries: int
    empty_relevance_queries: int
    mean_baseline_ndcg: float
    mean_reranked_ndcg: float
    mean_baseline_ild: float
    mean_reranked_ild: float
    mean_baseline_compliance: float
    mean_reranked_compliance: float
    ild_lift: float
    compliance_lift: float
    query_metrics: tuple[QueryEvalMetrics, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_id": self.suite_id,
            "total_queries": self.total_queries,
            "scored_ndcg_queries": self.scored_ndcg_queries,
            "empty_relevance_queries": self.empty_relevance_queries,
            "mean_baseline_ndcg": self.mean_baseline_ndcg,
            "mean_reranked_ndcg": self.mean_reranked_ndcg,
            "mean_baseline_ild": self.mean_baseline_ild,
            "mean_reranked_ild": self.mean_reranked_ild,
            "mean_baseline_compliance": self.mean_baseline_compliance,
            "mean_reranked_compliance": self.mean_reranked_compliance,
            "ild_lift": self.ild_lift,
            "compliance_lift": self.compliance_lift,
            "query_metrics": [m.to_dict() for m in self.query_metrics],
        }
