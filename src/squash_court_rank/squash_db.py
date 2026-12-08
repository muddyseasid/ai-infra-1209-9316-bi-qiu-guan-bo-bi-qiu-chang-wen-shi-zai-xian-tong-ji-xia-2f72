"""SQLite WAL storage backend with BEGIN IMMEDIATE optimistic locking and safe fallback."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from pathlib import Path
from typing import Any


class OptimisticLockConflictError(RuntimeError):
    """Raised when an expected policy version no longer matches the stored active version."""


class SquashVaultStore:
    """Transactional storage for squash policy snapshots and hash-chained ranking ledger."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        raw_path = str(db_path or os.environ.get("SQUASH_VAULT_DB", "/tmp/squash_court_vault.sqlite"))
        self.db_path = Path(raw_path)
        self._lock = threading.RLock()
        self.storage_mode = "sqlite_wal"
        self.fallback_reason = ""
        self._mem_policies: dict[tuple[str, int], dict[str, Any]] = {}
        self._mem_ledger: list[dict[str, Any]] = []
        self._init_backend()

    def _init_backend(self) -> None:
        with self._lock:
            try:
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
                try:
                    conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("PRAGMA synchronous=NORMAL;")
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS squash_policy_versions (
                            policy_id TEXT NOT NULL,
                            version INTEGER NOT NULL,
                            config_hash TEXT NOT NULL,
                            payload_json TEXT NOT NULL,
                            is_active INTEGER NOT NULL DEFAULT 0,
                            created_utc TEXT NOT NULL,
                            PRIMARY KEY (policy_id, version)
                        );
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS court_rank_ledger (
                            seq INTEGER PRIMARY KEY AUTOINCREMENT,
                            request_id TEXT NOT NULL,
                            policy_version INTEGER NOT NULL,
                            config_hash TEXT NOT NULL,
                            payload_json TEXT NOT NULL,
                            prev_hash TEXT NOT NULL,
                            entry_hash TEXT NOT NULL,
                            recorded_utc TEXT NOT NULL
                        );
                        """
                    )
                finally:
                    conn.close()
                self.storage_mode = "sqlite_wal"
                self.fallback_reason = ""
            except (OSError, sqlite3.Error) as exc:
                self.storage_mode = "memory_fallback"
                self.fallback_reason = f"{type(exc).__name__}: {exc}"

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        return conn

    def get_active_policy(self, policy_id: str | None = None) -> dict[str, Any] | None:
        with self._lock:
            if self.storage_mode == "sqlite_wal":
                try:
                    conn = self._connect()
                    try:
                        if policy_id:
                            row = conn.execute(
                                """
                                SELECT policy_id, version, config_hash, payload_json, created_utc
                                FROM squash_policy_versions
                                WHERE policy_id = ? AND is_active = 1
                                ORDER BY version DESC LIMIT 1
                                """,
                                (policy_id,),
                            ).fetchone()
                        else:
                            row = conn.execute(
                                """
                                SELECT policy_id, version, config_hash, payload_json, created_utc
                                FROM squash_policy_versions
                                WHERE is_active = 1
                                ORDER BY version DESC LIMIT 1
                                """
                            ).fetchone()
                        if row is None:
                            return None
                        return {
                            "policy_id": row["policy_id"],
                            "version": int(row["version"]),
                            "config_hash": row["config_hash"],
                            "payload": json.loads(row["payload_json"]),
                            "created_utc": row["created_utc"],
                        }
                    finally:
                        conn.close()
                except (OSError, sqlite3.Error) as exc:
                    self.storage_mode = "memory_fallback"
                    self.fallback_reason = f"{type(exc).__name__}: {exc}"
            active = [
                v for v in self._mem_policies.values()
                if v["is_active"] and (policy_id is None or v["policy_id"] == policy_id)
            ]
            if not active:
                return None
            chosen = max(active, key=lambda r: r["version"])
            return {
                "policy_id": chosen["policy_id"],
                "version": chosen["version"],
                "config_hash": chosen["config_hash"],
                "payload": json.loads(chosen["payload_json"]),
                "created_utc": chosen["created_utc"],
            }

    def list_policy_versions(self, policy_id: str) -> list[dict[str, Any]]:
        with self._lock:
            if self.storage_mode == "sqlite_wal":
                try:
                    conn = self._connect()
                    try:
                        rows = conn.execute(
                            """
                            SELECT policy_id, version, config_hash, is_active, created_utc
                            FROM squash_policy_versions
                            WHERE policy_id = ?
                            ORDER BY version ASC
                            """,
                            (policy_id,),
                        ).fetchall()
                        return [
                            {
                                "policy_id": r["policy_id"],
                                "version": int(r["version"]),
                                "config_hash": r["config_hash"],
                                "is_active": bool(r["is_active"]),
                                "created_utc": r["created_utc"],
                            }
                            for r in rows
                        ]
                    finally:
                        conn.close()
                except (OSError, sqlite3.Error) as exc:
                    self.storage_mode = "memory_fallback"
                    self.fallback_reason = f"{type(exc).__name__}: {exc}"
            rows = [v for v in self._mem_policies.values() if v["policy_id"] == policy_id]
            rows.sort(key=lambda r: r["version"])
            return [
                {
                    "policy_id": r["policy_id"],
                    "version": r["version"],
                    "config_hash": r["config_hash"],
                    "is_active": bool(r["is_active"]),
                    "created_utc": r["created_utc"],
                }
                for r in rows
            ]

    def publish_policy_atomic(
        self,
        policy_id: str,
        expected_version: int,
        new_version: int,
        config_hash: str,
        payload: dict[str, Any],
        created_utc: str,
    ) -> dict[str, Any]:
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        with self._lock:
            if self.storage_mode == "sqlite_wal":
                try:
                    conn = self._connect()
                    try:
                        conn.execute("BEGIN IMMEDIATE;")
                        row = conn.execute(
                            "SELECT MAX(version) AS max_v FROM squash_policy_versions WHERE policy_id = ?",
                            (policy_id,),
                        ).fetchone()
                        current_max = int(row["max_v"]) if row and row["max_v"] is not None else 0
                        active_row = conn.execute(
                            "SELECT version FROM squash_policy_versions WHERE policy_id = ? AND is_active = 1",
                            (policy_id,),
                        ).fetchone()
                        active_ver = int(active_row["version"]) if active_row else 0
                        if active_ver != expected_version:
                            conn.execute("ROLLBACK;")
                            raise OptimisticLockConflictError(
                                f"Expected active version {expected_version}, actual active version {active_ver}"
                            )
                        if new_version <= current_max:
                            conn.execute("ROLLBACK;")
                            raise OptimisticLockConflictError(
                                f"New version {new_version} must exceed max stored version {current_max}"
                            )
                        conn.execute(
                            "UPDATE squash_policy_versions SET is_active = 0 WHERE policy_id = ?",
                            (policy_id,),
                        )
                        conn.execute(
                            """
                            INSERT INTO squash_policy_versions (
                                policy_id, version, config_hash, payload_json, is_active, created_utc
                            ) VALUES (?, ?, ?, ?, 1, ?)
                            """,
                            (policy_id, new_version, config_hash, serialized, created_utc),
                        )
                        conn.execute("COMMIT;")
                        return {
                            "policy_id": policy_id,
                            "version": new_version,
                            "config_hash": config_hash,
                            "storage_mode": self.storage_mode,
                        }
                    except Exception:
                        try:
                            conn.execute("ROLLBACK;")
                        except sqlite3.Error:
                            pass
                        raise
                    finally:
                        conn.close()
                except OptimisticLockConflictError:
                    raise
                except (OSError, sqlite3.Error) as exc:
                    self.storage_mode = "memory_fallback"
                    self.fallback_reason = f"{type(exc).__name__}: {exc}"

            existing = [v for v in self._mem_policies.values() if v["policy_id"] == policy_id]
            current_max = max((v["version"] for v in existing), default=0)
            active_ver = max((v["version"] for v in existing if v["is_active"]), default=0)
            if active_ver != expected_version:
                raise OptimisticLockConflictError(
                    f"Expected active version {expected_version}, actual active version {active_ver}"
                )
            if new_version <= current_max:
                raise OptimisticLockConflictError(
                    f"New version {new_version} must exceed max stored version {current_max}"
                )
            for item in existing:
                item["is_active"] = 0
            self._mem_policies[(policy_id, new_version)] = {
                "policy_id": policy_id,
                "version": new_version,
                "config_hash": config_hash,
                "payload_json": serialized,
                "is_active": 1,
                "created_utc": created_utc,
            }
            return {
                "policy_id": policy_id,
                "version": new_version,
                "config_hash": config_hash,
                "storage_mode": self.storage_mode,
            }

    def rollback_policy_atomic(
        self,
        policy_id: str,
        expected_version: int,
        target_version: int,
    ) -> dict[str, Any]:
        with self._lock:
            if self.storage_mode == "sqlite_wal":
                try:
                    conn = self._connect()
                    try:
                        conn.execute("BEGIN IMMEDIATE;")
                        active_row = conn.execute(
                            "SELECT version FROM squash_policy_versions WHERE policy_id = ? AND is_active = 1",
                            (policy_id,),
                        ).fetchone()
                        active_ver = int(active_row["version"]) if active_row else 0
                        if active_ver != expected_version:
                            conn.execute("ROLLBACK;")
                            raise OptimisticLockConflictError(
                                f"Expected active version {expected_version}, actual active version {active_ver}"
                            )
                        target_row = conn.execute(
                            """
                            SELECT version, config_hash, payload_json, created_utc
                            FROM squash_policy_versions
                            WHERE policy_id = ? AND version = ?
                            """,
                            (policy_id, target_version),
                        ).fetchone()
                        if target_row is None:
                            conn.execute("ROLLBACK;")
                            raise KeyError(f"Policy version {target_version} not found for {policy_id}")
                        conn.execute(
                            "UPDATE squash_policy_versions SET is_active = 0 WHERE policy_id = ?",
                            (policy_id,),
                        )
                        conn.execute(
                            "UPDATE squash_policy_versions SET is_active = 1 WHERE policy_id = ? AND version = ?",
                            (policy_id, target_version),
                        )
                        conn.execute("COMMIT;")
                        return {
                            "policy_id": policy_id,
                            "version": int(target_row["version"]),
                            "config_hash": target_row["config_hash"],
                            "payload": json.loads(target_row["payload_json"]),
                            "created_utc": target_row["created_utc"],
                            "storage_mode": self.storage_mode,
                        }
                    except Exception:
                        try:
                            conn.execute("ROLLBACK;")
                        except sqlite3.Error:
                            pass
                        raise
                    finally:
                        conn.close()
                except (OptimisticLockConflictError, KeyError):
                    raise
                except (OSError, sqlite3.Error) as exc:
                    self.storage_mode = "memory_fallback"
                    self.fallback_reason = f"{type(exc).__name__}: {exc}"

            existing = [v for v in self._mem_policies.values() if v["policy_id"] == policy_id]
            active_ver = max((v["version"] for v in existing if v["is_active"]), default=0)
            if active_ver != expected_version:
                raise OptimisticLockConflictError(
                    f"Expected active version {expected_version}, actual active version {active_ver}"
                )
            key = (policy_id, target_version)
            if key not in self._mem_policies:
                raise KeyError(f"Policy version {target_version} not found for {policy_id}")
            for item in existing:
                item["is_active"] = 0
            target = self._mem_policies[key]
            target["is_active"] = 1
            return {
                "policy_id": policy_id,
                "version": target["version"],
                "config_hash": target["config_hash"],
                "payload": json.loads(target["payload_json"]),
                "created_utc": target["created_utc"],
                "storage_mode": self.storage_mode,
            }

    def append_ledger_entry(
        self,
        request_id: str,
        policy_version: int,
        config_hash: str,
        payload_json: str,
        prev_hash: str,
        entry_hash: str,
        recorded_utc: str,
    ) -> int:
        with self._lock:
            if self.storage_mode == "sqlite_wal":
                try:
                    conn = self._connect()
                    try:
                        conn.execute("BEGIN IMMEDIATE;")
                        cur = conn.execute(
                            """
                            INSERT INTO court_rank_ledger (
                                request_id, policy_version, config_hash, payload_json,
                                prev_hash, entry_hash, recorded_utc
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                request_id,
                                policy_version,
                                config_hash,
                                payload_json,
                                prev_hash,
                                entry_hash,
                                recorded_utc,
                            ),
                        )
                        seq = int(cur.lastrowid)
                        conn.execute("COMMIT;")
                        return seq
                    except Exception:
                        try:
                            conn.execute("ROLLBACK;")
                        except sqlite3.Error:
                            pass
                        raise
                    finally:
                        conn.close()
                except (OSError, sqlite3.Error) as exc:
                    self.storage_mode = "memory_fallback"
                    self.fallback_reason = f"{type(exc).__name__}: {exc}"

            seq = len(self._mem_ledger) + 1
            self._mem_ledger.append(
                {
                    "seq": seq,
                    "request_id": request_id,
                    "policy_version": policy_version,
                    "config_hash": config_hash,
                    "payload_json": payload_json,
                    "prev_hash": prev_hash,
                    "entry_hash": entry_hash,
                    "recorded_utc": recorded_utc,
                }
            )
            return seq

    def fetch_ledger_entries(self) -> list[dict[str, Any]]:
        with self._lock:
            if self.storage_mode == "sqlite_wal":
                try:
                    conn = self._connect()
                    try:
                        rows = conn.execute(
                            """
                            SELECT seq, request_id, policy_version, config_hash,
                                   payload_json, prev_hash, entry_hash, recorded_utc
                            FROM court_rank_ledger
                            ORDER BY seq ASC
                            """
                        ).fetchall()
                        return [dict(r) for r in rows]
                    finally:
                        conn.close()
                except (OSError, sqlite3.Error) as exc:
                    self.storage_mode = "memory_fallback"
                    self.fallback_reason = f"{type(exc).__name__}: {exc}"
            return [dict(item) for item in self._mem_ledger]

    def get_last_ledger_hash(self) -> str:
        entries = self.fetch_ledger_entries()
        if not entries:
            return "0" * 64
        return str(entries[-1]["entry_hash"])
