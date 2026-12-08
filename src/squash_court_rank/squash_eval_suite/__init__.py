"""Offline NDCG@k, ILD diversity, quota compliance, and dehumidification window evaluation suite."""

from squash_court_rank.squash_eval_suite.contracts import (
    QueryEvalMetrics,
    SuiteEvalReport,
)
from squash_court_rank.squash_eval_suite.service import (
    SquashEvalSuiteService,
    compute_ild,
    compute_max_consecutive_wallspeed,
    compute_ndcg_at_k,
    compute_window_compliance_rate,
)

__all__ = [
    "QueryEvalMetrics",
    "SquashEvalSuiteService",
    "SuiteEvalReport",
    "compute_ild",
    "compute_max_consecutive_wallspeed",
    "compute_ndcg_at_k",
    "compute_window_compliance_rate",
]
