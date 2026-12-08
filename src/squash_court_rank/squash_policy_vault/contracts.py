"""Data contracts for squash wall-speed quota & dehumidification policy versioning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class StalePolicyVersionError(RuntimeError):
    """Raised when a policy publish or rollback carries an outdated expected_version."""


class PolicyCycleError(ValueError):
    """Raised when the stage dependency DAG inside a policy contains a cycle."""


@dataclass(frozen=True)
class SquashPolicySnapshot:
    """Immutable versioned squash club ranking & dehumidification maintenance policy."""

    policy_id: str
    version: int
    config_hash: str
    effective_utc: str
    wall_speed_quotas: dict[str, float]
    max_slate_size: int
    scatter_window_size: int
    wallspeed_repeat_penalty: float
    tint_repeat_penalty: float
    temperature_scale: float
    ood_energy_threshold: float
    min_dew_margin_c: float
    freshness_decay_per_hour: float
    global_dehumid_windows: tuple[dict[str, str], ...]
    stage_dag: dict[str, list[str]]

    def to_payload(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "version": self.version,
            "effective_utc": self.effective_utc,
            "wall_speed_quotas": dict(self.wall_speed_quotas),
            "max_slate_size": self.max_slate_size,
            "scatter_window_size": self.scatter_window_size,
            "wallspeed_repeat_penalty": self.wallspeed_repeat_penalty,
            "tint_repeat_penalty": self.tint_repeat_penalty,
            "temperature_scale": self.temperature_scale,
            "ood_energy_threshold": self.ood_energy_threshold,
            "min_dew_margin_c": self.min_dew_margin_c,
            "freshness_decay_per_hour": self.freshness_decay_per_hour,
            "global_dehumid_windows": [dict(w) for w in self.global_dehumid_windows],
            "stage_dag": {k: list(v) for k, v in self.stage_dag.items()},
        }

    def to_dict(self) -> dict[str, Any]:
        data = self.to_payload()
        data["config_hash"] = self.config_hash
        return data


@dataclass(frozen=True)
class PolicyPublishReceipt:
    """Receipt returned after an atomic policy publish or rollback."""

    action: str
    policy_id: str
    previous_version: int
    active_version: int
    config_hash: str
    storage_mode: str
    notified_subscribers: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "policy_id": self.policy_id,
            "previous_version": self.previous_version,
            "active_version": self.active_version,
            "config_hash": self.config_hash,
            "storage_mode": self.storage_mode,
            "notified_subscribers": self.notified_subscribers,
        }
