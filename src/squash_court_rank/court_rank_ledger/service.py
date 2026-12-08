"""Hash-chained ranking ledger with tamper verification, config cache invalidation, and atomic export."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from squash_court_rank.court_rank_ledger.contracts import (
    AtomicExportReceipt,
    LedgerEntryRecord,
    LedgerSummaryCache,
    LedgerVerifyReport,
)
from squash_court_rank.squash_db import SquashVaultStore

GENESIS_HASH = "0" * 64


def compute_ledger_entry_hash(
    prev_hash: str,
    request_id: str,
    policy_version: int,
    config_hash: str,
    payload_json: str,
    recorded_utc: str,
) -> str:
    """Compute SHA-256 chain hash binding previous digest, policy version, and ranking payload."""
    material = "|".join(
        [
            prev_hash,
            request_id,
            str(int(policy_version)),
            config_hash,
            payload_json,
            recorded_utc,
        ]
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class CourtRankLedgerService:
    """Records squash court ranking decisions into a tamper-evident SHA-256 hash chain."""

    def __init__(
        self,
        store: SquashVaultStore | None = None,
        active_config_hash: str = "seed-default",
    ) -> None:
        self.store = store or SquashVaultStore()
        self._active_config_hash = active_config_hash
        self._summary_cache: dict[str, LedgerSummaryCache] = {}
        self._invalidation_count = 0

    @property
    def active_config_hash(self) -> str:
        return self._active_config_hash

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    def invalidate_for_config(self, new_config_hash: str) -> None:
        """Invalidate cached ledger summary view whenever active policy config_hash changes."""
        if new_config_hash != self._active_config_hash:
            self._summary_cache.clear()
            self._invalidation_count += 1
        self._active_config_hash = new_config_hash

    def record_ranking_decision(
        self,
        request_id: str,
        policy_version: int,
        config_hash: str,
        decision_payload: Mapping[str, Any],
        recorded_utc: str | None = None,
    ) -> LedgerEntryRecord:
        ts = recorded_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        canonical_payload = json.dumps(
            dict(decision_payload),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        prev_hash = self.store.get_last_ledger_hash()
        entry_hash = compute_ledger_entry_hash(
            prev_hash=prev_hash,
            request_id=request_id,
            policy_version=int(policy_version),
            config_hash=config_hash,
            payload_json=canonical_payload,
            recorded_utc=ts,
        )
        seq = self.store.append_ledger_entry(
            request_id=request_id,
            policy_version=int(policy_version),
            config_hash=config_hash,
            payload_json=canonical_payload,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            recorded_utc=ts,
        )
        self._summary_cache.clear()
        return LedgerEntryRecord(
            seq=seq,
            request_id=request_id,
            policy_version=int(policy_version),
            config_hash=config_hash,
            payload=json.loads(canonical_payload),
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            recorded_utc=ts,
        )

    def list_entries(self) -> list[LedgerEntryRecord]:
        rows = self.store.fetch_ledger_entries()
        return [
            LedgerEntryRecord(
                seq=int(r["seq"]),
                request_id=str(r["request_id"]),
                policy_version=int(r["policy_version"]),
                config_hash=str(r["config_hash"]),
                payload=json.loads(str(r["payload_json"])),
                prev_hash=str(r["prev_hash"]),
                entry_hash=str(r["entry_hash"]),
                recorded_utc=str(r["recorded_utc"]),
            )
            for r in rows
        ]

    def verify_chain(self) -> LedgerVerifyReport:
        rows = self.store.fetch_ledger_entries()
        expected_prev = GENESIS_HASH
        for row in rows:
            seq = int(row["seq"])
            if str(row["prev_hash"]) != expected_prev:
                return LedgerVerifyReport(
                    valid=False,
                    total_entries=len(rows),
                    head_hash=expected_prev,
                    broken_seq=seq,
                    failure_reason=f"PREV_HASH_MISMATCH at seq={seq}",
                )
            recomputed = compute_ledger_entry_hash(
                prev_hash=str(row["prev_hash"]),
                request_id=str(row["request_id"]),
                policy_version=int(row["policy_version"]),
                config_hash=str(row["config_hash"]),
                payload_json=str(row["payload_json"]),
                recorded_utc=str(row["recorded_utc"]),
            )
            if recomputed != str(row["entry_hash"]):
                return LedgerVerifyReport(
                    valid=False,
                    total_entries=len(rows),
                    head_hash=expected_prev,
                    broken_seq=seq,
                    failure_reason=f"ENTRY_HASH_TAMPERED at seq={seq}",
                )
            expected_prev = str(row["entry_hash"])
        return LedgerVerifyReport(
            valid=True,
            total_entries=len(rows),
            head_hash=expected_prev,
            broken_seq=None,
            failure_reason="",
        )

    def get_summary(self) -> LedgerSummaryCache:
        cached = self._summary_cache.get(self._active_config_hash)
        if cached is not None:
            return cached
        rows = self.store.fetch_ledger_entries()
        matching = sum(1 for r in rows if str(r["config_hash"]) == self._active_config_hash)
        head = str(rows[-1]["entry_hash"]) if rows else GENESIS_HASH
        summary = LedgerSummaryCache(
            config_hash=self._active_config_hash,
            matching_entries=matching,
            all_entries=len(rows),
            head_hash=head,
        )
        self._summary_cache[self._active_config_hash] = summary
        return summary

    def export_json_atomic(self, destination: str | Path) -> AtomicExportReceipt:
        """Write full verified ledger to a temp file, fsync, and os.replace atomically."""
        dest_path = Path(destination)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        verify = self.verify_chain()
        entries = [entry.to_dict() for entry in self.list_entries()]
        envelope = {
            "active_config_hash": self._active_config_hash,
            "chain_verification": verify.to_dict(),
            "entries": entries,
        }
        encoded = (json.dumps(envelope, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
        file_sha = hashlib.sha256(encoded).hexdigest()

        fd, tmp_name = tempfile.mkstemp(prefix=".ledger_tmp_", suffix=".json", dir=str(dest_path.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, dest_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

        return AtomicExportReceipt(
            output_path=str(dest_path),
            bytes_written=len(encoded),
            entry_count=len(entries),
            file_sha256=file_sha,
            chain_valid=verify.valid,
        )
