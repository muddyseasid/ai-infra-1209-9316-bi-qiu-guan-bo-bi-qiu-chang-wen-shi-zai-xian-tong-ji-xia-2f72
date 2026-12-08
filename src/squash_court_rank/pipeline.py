"""End-to-end orchestrator wiring all 8 squash court ranking modules in strict DAG order."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from squash_court_rank.bounce_welford_norm import BounceWelfordNormService
from squash_court_rank.court_rank_ledger import CourtRankLedgerService
from squash_court_rank.court_safety_ranker import CourtSafetyRankerService, SafetyRankerConfig
from squash_court_rank.dehumid_maint_rerank import (
    DehumidMaintRerankService,
    DehumidPolicyConfig,
    DehumidWindowSpec,
)
from squash_court_rank.player_ctx_prep import PlayerCtxPrepService
from squash_court_rank.squash_db import SquashVaultStore
from squash_court_rank.squash_eval_suite import SquashEvalSuiteService
from squash_court_rank.squash_policy_vault import SquashPolicySnapshot, SquashPolicyVaultService
from squash_court_rank.wallspeed_div_mixer import DiversityMixerConfig, WallSpeedDivMixerService

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _default_policy_path() -> Path:
    env_val = os.environ.get("SQUASH_POLICY_PATH")
    return Path(env_val) if env_val else PROJECT_ROOT / "configs" / "squash_policy.json"


def _default_seed_path() -> Path:
    env_val = os.environ.get("SQUASH_SEED_PATH")
    return Path(env_val) if env_val else PROJECT_ROOT / "configs" / "squash_seed.json"


class SquashRankingPipeline:
    """Coordinates intake, Welford normalization, fine ranking, scatter, dehumid rerank, and ledger."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
        seed_path: str | Path | None = None,
    ) -> None:
        self.store = SquashVaultStore(db_path=db_path)
        pol_file = Path(policy_path) if policy_path else _default_policy_path()
        seed_file = Path(seed_path) if seed_path else _default_seed_path()

        seed_policy = json.loads(pol_file.read_text(encoding="utf-8"))
        seed_data = json.loads(seed_file.read_text(encoding="utf-8"))

        self.policy_vault = SquashPolicyVaultService(store=self.store, seed_policy=seed_policy)
        active = self.policy_vault.get_active_policy(seed_policy["policy_id"])

        self.ctx_prep = PlayerCtxPrepService()
        self.welford_norm = BounceWelfordNormService()
        self.welford_norm.load_baseline_stats(seed_data["baseline_stats"])

        self.safety_ranker = CourtSafetyRankerService(
            config=self._build_ranker_config(active),
            weights=seed_data.get("ranker_weights"),
        )
        self.diversity_mixer = WallSpeedDivMixerService(
            config=self._build_mixer_config(active),
        )
        self.dehumid_rerank = DehumidMaintRerankService(
            policy_config=self._build_dehumid_config(active),
        )
        self.ledger = CourtRankLedgerService(
            store=self.store,
            active_config_hash=active.config_hash,
        )
        self.eval_suite = SquashEvalSuiteService()
        self._calibration_probes = list(seed_data.get("calibration_probes") or [])

        # Wire policy config_hash invalidation broadcast to M3, M4, M5, M7
        self.policy_vault.register_invalidation_listener(self._on_policy_updated)

    @staticmethod
    def _build_ranker_config(snapshot: SquashPolicySnapshot) -> SafetyRankerConfig:
        return SafetyRankerConfig(
            config_hash=snapshot.config_hash,
            temperature_scale=snapshot.temperature_scale,
            ood_energy_threshold=snapshot.ood_energy_threshold,
            min_dew_margin_c=snapshot.min_dew_margin_c,
        )

    @staticmethod
    def _build_mixer_config(snapshot: SquashPolicySnapshot) -> DiversityMixerConfig:
        return DiversityMixerConfig(
            wall_speed_quotas=dict(snapshot.wall_speed_quotas),
            max_slate_size=snapshot.max_slate_size,
            scatter_window_size=snapshot.scatter_window_size,
            wallspeed_repeat_penalty=snapshot.wallspeed_repeat_penalty,
            tint_repeat_penalty=snapshot.tint_repeat_penalty,
        )

    @staticmethod
    def _build_dehumid_config(snapshot: SquashPolicySnapshot) -> DehumidPolicyConfig:
        windows = tuple(
            DehumidWindowSpec(
                window_id=str(w.get("window_id", "HVAC")),
                court_wing=str(w.get("court_wing", "all")),
                start_utc=str(w["start_utc"]),
                end_utc=str(w["end_utc"]),
                reason=str(w.get("reason", "dehumidification")),
            )
            for w in snapshot.global_dehumid_windows
        )
        return DehumidPolicyConfig(
            config_hash=snapshot.config_hash,
            freshness_decay_per_hour=snapshot.freshness_decay_per_hour,
            global_dehumid_windows=windows,
        )

    def _on_policy_updated(self, snapshot: SquashPolicySnapshot) -> None:
        self.safety_ranker.invalidate_for_config(self._build_ranker_config(snapshot))
        self.diversity_mixer.config = self._build_mixer_config(snapshot)
        self.dehumid_rerank.invalidate_for_config(self._build_dehumid_config(snapshot))
        self.ledger.invalidate_for_config(snapshot.config_hash)

    def active_policy(self) -> SquashPolicySnapshot:
        return self.policy_vault.get_active_policy()

    def publish_policy(
        self,
        new_policy: Mapping[str, Any],
        expected_version: int,
        new_version: int | None = None,
    ) -> dict[str, Any]:
        receipt = self.policy_vault.publish_policy(
            new_policy=new_policy,
            expected_version=expected_version,
            new_version=new_version,
        )
        return receipt.to_dict()

    def rollback_policy(
        self,
        policy_id: str,
        expected_version: int,
        target_version: int,
    ) -> dict[str, Any]:
        receipt = self.policy_vault.rollback_policy(
            policy_id=policy_id,
            expected_version=expected_version,
            target_version=target_version,
        )
        return receipt.to_dict()

    def rank_booking_request(self, payload: Mapping[str, Any], record_ledger: bool = True) -> dict[str, Any]:
        policy = self.active_policy()
        intake = self.ctx_prep.intake_request(dict(payload))
        norm_batch = self.welford_norm.normalize_candidates(
            intake.accepted_candidates,
            use_frozen_baseline=True,
        )
        ranked = self.safety_ranker.rank_candidates(norm_batch.vectors)
        mixed = self.diversity_mixer.mix_slate(
            ranked.ranked_courts,
            total_slots=min(policy.max_slate_size, len(ranked.ranked_courts)),
        )
        wing_map = {c.court_id: c.court_wing for c in intake.accepted_candidates}
        reranked = self.dehumid_rerank.rerank_with_windows(
            mixed.slate,
            requested_slot_start_utc=intake.player_context.requested_slot_utc,
            slot_duration_min=intake.player_context.slot_duration_min,
            court_wings=wing_map,
        )

        ledger_entry = None
        if record_ledger:
            decision_body = {
                "context_fingerprint": intake.context_fingerprint,
                "final_court_ids": [s.court_id for s in reranked.final_slate],
                "ood_rejected_ids": [o.court_id for o in ranked.ood_courts],
                "maint_excluded_ids": [e.court_id for e in reranked.excluded_courts],
                "quota_conserved_sum": mixed.quota_plan.conserved_sum,
            }
            ledger_entry = self.ledger.record_ranking_decision(
                request_id=intake.player_context.request_id,
                policy_version=policy.version,
                config_hash=policy.config_hash,
                decision_payload=decision_body,
            ).to_dict()

        return {
            "request_id": intake.player_context.request_id,
            "policy_version": policy.version,
            "config_hash": policy.config_hash,
            "storage_mode": self.store.storage_mode,
            "intake": intake.to_dict(),
            "normalization": norm_batch.to_dict(),
            "safety_ranking": ranked.to_dict(),
            "diversity_mixing": mixed.to_dict(),
            "dehumid_rerank": reranked.to_dict(),
            "ledger_entry": ledger_entry,
        }

    def check_batch_invariance(self, payloads: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Compare batch=1 individual scoring against padded batch=N scoring across requests."""
        per_req_vectors = []
        max_len = 0
        for p in payloads:
            intake = self.ctx_prep.intake_request(dict(p))
            norm = self.welford_norm.normalize_candidates(intake.accepted_candidates, use_frozen_baseline=True)
            per_req_vectors.append(list(norm.vectors))
            max_len = max(max_len, len(norm.vectors))

        single_scores = [
            [self.safety_ranker.score_single_court(vec) for vec in vecs]
            for vecs in per_req_vectors
        ]
        padded_vecs = []
        valid_mask = []
        for vecs in per_req_vectors:
            pad_n = max_len - len(vecs)
            padded_vecs.append(list(vecs) + [None] * pad_n)
            valid_mask.append([True] * len(vecs) + [False] * pad_n)

        batched_scores = self.safety_ranker.score_padded_batch(padded_vecs, valid_mask)
        max_abs_diff = 0.0
        for s_row, b_row in zip(single_scores, batched_scores):
            for s_item, b_item in zip(s_row, b_row[: len(s_row)]):
                assert b_item is not None
                diff = max(
                    abs(s_item.fine_score - b_item.fine_score),
                    abs(s_item.helmholtz_energy - b_item.helmholtz_energy),
                    max(abs(a - b) for a, b in zip(s_item.calibrated_probs, b_item.calibrated_probs)),
                )
                max_abs_diff = max(max_abs_diff, diff)

        return {
            "request_count": len(payloads),
            "padded_width": max_len,
            "max_abs_diff": max_abs_diff,
            "batch_invariant": max_abs_diff < 1e-6,
        }

    def run_calibration_check(self) -> dict[str, Any]:
        return self.safety_ranker.fit_temperature_scaler(self._calibration_probes).to_dict()

    def run_eval_bench(self, bench_payload: Mapping[str, Any]) -> dict[str, Any]:
        return self.eval_suite.evaluate_suite(bench_payload).to_dict()
