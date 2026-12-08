"""Unit tests for squash_policy_vault optimistic locking, DAG cycle check, and rollback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from squash_court_rank.squash_db import SquashVaultStore
from squash_court_rank.squash_policy_vault import (
    PolicyCycleError,
    SquashPolicyVaultService,
    StalePolicyVersionError,
    compute_policy_config_hash,
    detect_stage_dag_cycles,
)


class TestSquashPolicyVault(unittest.TestCase):
    """Validates SQLite WAL BEGIN IMMEDIATE optimistic locks, DAG cycle checks, and broadcast."""

    def _seed_policy(self) -> dict:
        return {
            "policy_id": "club-winter-2026",
            "version": 1,
            "effective_utc": "2026-12-07T00:00:00Z",
            "wall_speed_quotas": {"slow_high_grip": 0.4, "medium_tour": 0.35, "fast_slick": 0.25},
            "max_slate_size": 6,
            "scatter_window_size": 3,
            "wallspeed_repeat_penalty": 0.28,
            "tint_repeat_penalty": 0.16,
            "temperature_scale": 1.32,
            "ood_energy_threshold": -0.85,
            "min_dew_margin_c": 1.5,
            "freshness_decay_per_hour": 0.085,
            "global_dehumid_windows": [],
            "stage_dag": {
                "player_ctx_prep": [],
                "bounce_welford_norm": ["player_ctx_prep"],
                "court_safety_ranker": ["bounce_welford_norm"],
            },
        }

    def test_seed_publish_and_version_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SquashVaultStore(Path(tmp) / "vault.sqlite")
            vault = SquashPolicyVaultService(store=store, seed_policy=self._seed_policy())
            v1 = vault.get_active_policy("club-winter-2026")
            self.assertEqual(v1.version, 1)

            updated = self._seed_policy()
            updated["max_slate_size"] = 8
            receipt = vault.publish_policy(updated, expected_version=1)
            self.assertEqual(receipt.active_version, 2)
            self.assertNotEqual(receipt.config_hash, v1.config_hash)
            versions = vault.list_versions("club-winter-2026")
            self.assertEqual([v["version"] for v in versions], [1, 2])
            self.assertTrue(versions[1]["is_active"])

    def test_stale_version_conflict_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SquashVaultStore(Path(tmp) / "vault.sqlite")
            vault = SquashPolicyVaultService(store=store, seed_policy=self._seed_policy())
            p2 = self._seed_policy()
            p2["temperature_scale"] = 1.5
            vault.publish_policy(p2, expected_version=1)

            stale_p = self._seed_policy()
            stale_p["temperature_scale"] = 2.1
            with self.assertRaises(StalePolicyVersionError):
                vault.publish_policy(stale_p, expected_version=1)
            self.assertEqual(vault.get_active_policy("club-winter-2026").temperature_scale, 1.5)

    def test_rollback_restores_prior_config_hash_and_notifies(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SquashVaultStore(Path(tmp) / "vault.sqlite")
            vault = SquashPolicyVaultService(store=store, seed_policy=self._seed_policy())
            seen_hashes: list[str] = []
            vault.register_invalidation_listener(lambda snap: seen_hashes.append(snap.config_hash))

            v1_hash = vault.get_active_policy().config_hash
            p2 = self._seed_policy()
            p2["min_dew_margin_c"] = 2.5
            pub = vault.publish_policy(p2, expected_version=1)
            rb = vault.rollback_policy("club-winter-2026", expected_version=2, target_version=1)
            self.assertEqual(rb.action, "rollback")
            self.assertEqual(rb.active_version, 1)
            self.assertEqual(rb.config_hash, v1_hash)
            self.assertEqual(seen_hashes, [pub.config_hash, v1_hash])

    def test_dag_cycle_detection_blocks_publish(self) -> None:
        cycle = detect_stage_dag_cycles(
            {
                "stage_a": ["stage_b"],
                "stage_b": ["stage_c"],
                "stage_c": ["stage_a"],
            }
        )
        self.assertGreaterEqual(len(cycle), 3)
        self.assertEqual(cycle[0], cycle[-1])

        with tempfile.TemporaryDirectory() as tmp:
            store = SquashVaultStore(Path(tmp) / "vault.sqlite")
            vault = SquashPolicyVaultService(store=store, seed_policy=self._seed_policy())
            cyclic_pol = self._seed_policy()
            cyclic_pol["stage_dag"] = {"a": ["b"], "b": ["a"]}
            with self.assertRaises(PolicyCycleError):
                vault.publish_policy(cyclic_pol, expected_version=1)

    def test_config_hash_is_order_independent_for_quotas(self) -> None:
        p_a = self._seed_policy()
        p_b = self._seed_policy()
        p_b["wall_speed_quotas"] = {"fast_slick": 0.25, "slow_high_grip": 0.4, "medium_tour": 0.35}
        self.assertEqual(compute_policy_config_hash(p_a), compute_policy_config_hash(p_b))

    def test_rollback_stale_version_raises_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SquashVaultStore(Path(tmp) / "vault.sqlite")
            vault = SquashPolicyVaultService(store=store, seed_policy=self._seed_policy())
            p2 = self._seed_policy()
            p2["max_slate_size"] = 7
            vault.publish_policy(p2, expected_version=1)
            with self.assertRaises(StalePolicyVersionError):
                vault.rollback_policy("club-winter-2026", expected_version=1, target_version=1)


if __name__ == "__main__":
    unittest.main()
