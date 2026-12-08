"""SQLite WAL BEGIN IMMEDIATE optimistic-locked policy vault and config_hash broadcaster."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from squash_court_rank.squash_db import OptimisticLockConflictError, SquashVaultStore
from squash_court_rank.squash_policy_vault.contracts import (
    PolicyCycleError,
    PolicyPublishReceipt,
    SquashPolicySnapshot,
    StalePolicyVersionError,
)


def compute_policy_config_hash(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 fingerprint across ranking, quota, and window parameters."""
    canonical = {
        "policy_id": str(payload.get("policy_id", "")),
        "wall_speed_quotas": {
            str(k): round(float(v), 8)
            for k, v in sorted((payload.get("wall_speed_quotas") or {}).items())
        },
        "max_slate_size": int(payload.get("max_slate_size", 6)),
        "scatter_window_size": int(payload.get("scatter_window_size", 3)),
        "wallspeed_repeat_penalty": round(float(payload.get("wallspeed_repeat_penalty", 0.28)), 8),
        "tint_repeat_penalty": round(float(payload.get("tint_repeat_penalty", 0.16)), 8),
        "temperature_scale": round(float(payload.get("temperature_scale", 1.32)), 8),
        "ood_energy_threshold": round(float(payload.get("ood_energy_threshold", -0.85)), 8),
        "min_dew_margin_c": round(float(payload.get("min_dew_margin_c", 1.5)), 8),
        "freshness_decay_per_hour": round(float(payload.get("freshness_decay_per_hour", 0.085)), 8),
        "global_dehumid_windows": [
            dict(w) for w in (payload.get("global_dehumid_windows") or [])
        ],
        "stage_dag": {
            str(k): sorted(str(x) for x in (v or []))
            for k, v in sorted((payload.get("stage_dag") or {}).items())
        },
    }
    raw = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def detect_stage_dag_cycles(stage_dag: Mapping[str, list[str]]) -> list[str]:
    """Detect directed cycles in stage dependency graph; returns cycle path or empty list."""
    state: dict[str, int] = {}
    stack: list[str] = []

    def dfs(node: str) -> list[str]:
        state[node] = 1
        stack.append(node)
        for dep in stage_dag.get(node, ()):
            dep_state = state.get(dep, 0)
            if dep_state == 1:
                idx = stack.index(dep)
                return stack[idx:] + [dep]
            if dep_state == 0:
                found = dfs(dep)
                if found:
                    return found
        stack.pop()
        state[node] = 2
        return []

    for node_name in sorted(stage_dag):
        if state.get(node_name, 0) == 0:
            cycle = dfs(node_name)
            if cycle:
                return cycle
    return []


def _snapshot_from_dict(data: Mapping[str, Any], version_override: int | None = None) -> SquashPolicySnapshot:
    quotas = {str(k): float(v) for k, v in (data.get("wall_speed_quotas") or {}).items()}
    if not quotas or sum(quotas.values()) <= 0.0 or any(v < 0.0 or not math.isfinite(v) for v in quotas.values()):
        raise ValueError("wall_speed_quotas must be non-empty with non-negative finite weights")
    temp_scale = float(data.get("temperature_scale", 1.32))
    if temp_scale <= 0.0 or not math.isfinite(temp_scale):
        raise ValueError(f"temperature_scale must be > 0, got {temp_scale}")
    stage_dag = {str(k): [str(d) for d in (v or [])] for k, v in (data.get("stage_dag") or {}).items()}
    cycle = detect_stage_dag_cycles(stage_dag)
    if cycle:
        raise PolicyCycleError("Stage dependency cycle detected: " + " -> ".join(cycle))

    ver = int(version_override if version_override is not None else data.get("version", 1))
    windows = tuple(dict(w) for w in (data.get("global_dehumid_windows") or ()))
    policy_id = str(data.get("policy_id", "club-winter-2026")).strip() or "club-winter-2026"
    effective_utc = str(
        data.get("effective_utc") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    config_hash = compute_policy_config_hash(
        {
            **data,
            "policy_id": policy_id,
            "wall_speed_quotas": quotas,
            "temperature_scale": temp_scale,
            "global_dehumid_windows": list(windows),
            "stage_dag": stage_dag,
        }
    )
    return SquashPolicySnapshot(
        policy_id=policy_id,
        version=ver,
        config_hash=config_hash,
        effective_utc=effective_utc,
        wall_speed_quotas=quotas,
        max_slate_size=int(data.get("max_slate_size", 6)),
        scatter_window_size=int(data.get("scatter_window_size", 3)),
        wallspeed_repeat_penalty=float(data.get("wallspeed_repeat_penalty", 0.28)),
        tint_repeat_penalty=float(data.get("tint_repeat_penalty", 0.16)),
        temperature_scale=temp_scale,
        ood_energy_threshold=float(data.get("ood_energy_threshold", -0.85)),
        min_dew_margin_c=float(data.get("min_dew_margin_c", 1.5)),
        freshness_decay_per_hour=float(data.get("freshness_decay_per_hour", 0.085)),
        global_dehumid_windows=windows,
        stage_dag=stage_dag,
    )


class SquashPolicyVaultService:
    """Manages versioned squash ranking policies with optimistic locking and cache invalidation."""

    def __init__(
        self,
        store: SquashVaultStore | None = None,
        seed_policy: Mapping[str, Any] | None = None,
    ) -> None:
        self.store = store or SquashVaultStore()
        self._listeners: list[Callable[[SquashPolicySnapshot], None]] = []
        if seed_policy is not None and self.store.get_active_policy(str(seed_policy.get("policy_id", ""))) is None:
            snap = _snapshot_from_dict(seed_policy, version_override=int(seed_policy.get("version", 1)))
            self.store.publish_policy_atomic(
                policy_id=snap.policy_id,
                expected_version=0,
                new_version=snap.version,
                config_hash=snap.config_hash,
                payload=snap.to_payload(),
                created_utc=snap.effective_utc,
            )

    @classmethod
    def from_policy_file(cls, policy_path: str | Path, store: SquashVaultStore | None = None) -> "SquashPolicyVaultService":
        raw = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        return cls(store=store, seed_policy=raw)

    def register_invalidation_listener(self, callback: Callable[[SquashPolicySnapshot], None]) -> None:
        self._listeners.append(callback)

    def _broadcast(self, snapshot: SquashPolicySnapshot) -> int:
        for cb in self._listeners:
            cb(snapshot)
        return len(self._listeners)

    def get_active_policy(self, policy_id: str | None = None) -> SquashPolicySnapshot:
        row = self.store.get_active_policy(policy_id)
        if row is None:
            raise KeyError(f"No active policy found for {policy_id or '<any>'}")
        return _snapshot_from_dict(row["payload"], version_override=int(row["version"]))

    def list_versions(self, policy_id: str) -> list[dict[str, Any]]:
        return self.store.list_policy_versions(policy_id)

    def publish_policy(
        self,
        new_policy: Mapping[str, Any],
        expected_version: int,
        new_version: int | None = None,
    ) -> PolicyPublishReceipt:
        target_ver = int(new_version if new_version is not None else expected_version + 1)
        snap = _snapshot_from_dict(new_policy, version_override=target_ver)
        try:
            res = self.store.publish_policy_atomic(
                policy_id=snap.policy_id,
                expected_version=int(expected_version),
                new_version=snap.version,
                config_hash=snap.config_hash,
                payload=snap.to_payload(),
                created_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
        except OptimisticLockConflictError as exc:
            raise StalePolicyVersionError(str(exc)) from exc
        notified = self._broadcast(snap)
        return PolicyPublishReceipt(
            action="publish",
            policy_id=snap.policy_id,
            previous_version=int(expected_version),
            active_version=snap.version,
            config_hash=snap.config_hash,
            storage_mode=str(res["storage_mode"]),
            notified_subscribers=notified,
        )

    def rollback_policy(
        self,
        policy_id: str,
        expected_version: int,
        target_version: int,
    ) -> PolicyPublishReceipt:
        try:
            res = self.store.rollback_policy_atomic(
                policy_id=policy_id,
                expected_version=int(expected_version),
                target_version=int(target_version),
            )
        except OptimisticLockConflictError as exc:
            raise StalePolicyVersionError(str(exc)) from exc
        snap = _snapshot_from_dict(res["payload"], version_override=int(res["version"]))
        notified = self._broadcast(snap)
        return PolicyPublishReceipt(
            action="rollback",
            policy_id=snap.policy_id,
            previous_version=int(expected_version),
            active_version=snap.version,
            config_hash=snap.config_hash,
            storage_mode=str(res["storage_mode"]),
            notified_subscribers=notified,
        )
