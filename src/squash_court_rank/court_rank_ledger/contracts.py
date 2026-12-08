"""Data contracts for SHA-256 hash-chained ranking audit ledger and atomic export."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LedgerEntryRecord:
    """Single immutable SHA-256 hash-chained court ranking audit entry."""

    seq: int
    request_id: str
    policy_version: int
    config_hash: str
    payload: dict[str, Any]
    prev_hash: str
    entry_hash: str
    recorded_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "request_id": self.request_id,
            "policy_version": self.policy_version,
            "config_hash": self.config_hash,
            "payload": self.payload,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "recorded_utc": self.recorded_utc,
        }


@dataclass(frozen=True)
class LedgerVerifyReport:
    """Result of full hash-chain integrity verification across all ledger entries."""

    valid: bool
    total_entries: int
    head_hash: str
    broken_seq: int | None
    failure_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "total_entries": self.total_entries,
            "head_hash": self.head_hash,
            "broken_seq": self.broken_seq,
            "failure_reason": self.failure_reason,
        }


@dataclass(frozen=True)
class LedgerSummaryCache:
    """Policy-scoped cached summary of ledger activity invalidated on config_hash changes."""

    config_hash: str
    matching_entries: int
    all_entries: int
    head_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_hash": self.config_hash,
            "matching_entries": self.matching_entries,
            "all_entries": self.all_entries,
            "head_hash": self.head_hash,
        }


@dataclass(frozen=True)
class AtomicExportReceipt:
    """Receipt emitted after fsync + atomic os.replace JSON ledger export."""

    output_path: str
    bytes_written: int
    entry_count: int
    file_sha256: str
    chain_valid: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": self.output_path,
            "bytes_written": self.bytes_written,
            "entry_count": self.entry_count,
            "file_sha256": self.file_sha256,
            "chain_valid": self.chain_valid,
        }
