"""Unit tests for court_rank_ledger SHA-256 hash chain, tamper detection, and atomic export."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from squash_court_rank.court_rank_ledger import CourtRankLedgerService
from squash_court_rank.squash_db import SquashVaultStore


class TestCourtRankLedger(unittest.TestCase):
    """Validates SHA-256 hash chaining, tamper detection, cache invalidation, and atomic export."""

    def test_hash_chain_links_sequential_entries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SquashVaultStore(Path(tmp) / "ledger.sqlite")
            ledger = CourtRankLedgerService(store=store, active_config_hash="cfg-1")
            e1 = ledger.record_ranking_decision("REQ-1", 1, "cfg-1", {"courts": ["GL-01"]})
            e2 = ledger.record_ranking_decision("REQ-2", 1, "cfg-1", {"courts": ["GL-02"]})
            self.assertEqual(e1.prev_hash, "0" * 64)
            self.assertEqual(e2.prev_hash, e1.entry_hash)
            report = ledger.verify_chain()
            self.assertTrue(report.valid)
            self.assertEqual(report.total_entries, 2)
            self.assertEqual(report.head_hash, e2.entry_hash)

    def test_tamper_payload_detected_by_verify_chain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ledger.sqlite"
            store = SquashVaultStore(db_path)
            ledger = CourtRankLedgerService(store=store, active_config_hash="cfg-1")
            ledger.record_ranking_decision("REQ-1", 1, "cfg-1", {"courts": ["GL-01"]})
            ledger.record_ranking_decision("REQ-2", 1, "cfg-1", {"courts": ["GL-02"]})

            conn = sqlite3.connect(str(db_path))
            conn.execute("UPDATE court_rank_ledger SET payload_json = '{\"courts\":[\"TAMPERED\"]}' WHERE seq = 1")
            conn.commit()
            conn.close()

            report = ledger.verify_chain()
            self.assertFalse(report.valid)
            self.assertEqual(report.broken_seq, 1)
            self.assertIn("ENTRY_HASH_TAMPERED", report.failure_reason)

    def test_broken_prev_hash_detected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "ledger.sqlite"
            store = SquashVaultStore(db_path)
            ledger = CourtRankLedgerService(store=store, active_config_hash="cfg-1")
            ledger.record_ranking_decision("REQ-1", 1, "cfg-1", {"courts": ["GL-01"]})
            ledger.record_ranking_decision("REQ-2", 1, "cfg-1", {"courts": ["GL-02"]})

            conn = sqlite3.connect(str(db_path))
            conn.execute("UPDATE court_rank_ledger SET prev_hash = 'deadbeef' WHERE seq = 2")
            conn.commit()
            conn.close()

            report = ledger.verify_chain()
            self.assertFalse(report.valid)
            self.assertEqual(report.broken_seq, 2)
            self.assertIn("PREV_HASH_MISMATCH", report.failure_reason)

    def test_atomic_json_export_writes_clean_verified_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            store = SquashVaultStore(tmp_dir / "ledger.sqlite")
            ledger = CourtRankLedgerService(store=store, active_config_hash="cfg-1")
            ledger.record_ranking_decision("REQ-1", 1, "cfg-1", {"courts": ["GL-01", "GL-02"]})

            export_file = tmp_dir / "exports" / "ledger_snapshot.json"
            receipt = ledger.export_json_atomic(export_file)
            self.assertTrue(export_file.is_file())
            self.assertTrue(receipt.chain_valid)
            self.assertEqual(receipt.entry_count, 1)
            data = json.loads(export_file.read_text(encoding="utf-8"))
            self.assertEqual(len(data["entries"]), 1)
            self.assertFalse(any(p.name.startswith(".ledger_tmp_") for p in export_file.parent.iterdir()))

    def test_summary_cache_invalidated_when_config_hash_changes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SquashVaultStore(Path(tmp) / "ledger.sqlite")
            ledger = CourtRankLedgerService(store=store, active_config_hash="cfg-v1")
            ledger.record_ranking_decision("REQ-1", 1, "cfg-v1", {"courts": ["GL-01"]})
            s1 = ledger.get_summary()
            self.assertEqual(s1.matching_entries, 1)

            ledger.invalidate_for_config("cfg-v2")
            self.assertEqual(ledger.invalidation_count, 1)
            s2 = ledger.get_summary()
            self.assertEqual(s2.config_hash, "cfg-v2")
            self.assertEqual(s2.matching_entries, 0)
            self.assertEqual(s2.all_entries, 1)

    def test_empty_ledger_verifies_valid_with_genesis_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SquashVaultStore(Path(tmp) / "empty.sqlite")
            ledger = CourtRankLedgerService(store=store)
            report = ledger.verify_chain()
            self.assertTrue(report.valid)
            self.assertEqual(report.total_entries, 0)
            self.assertEqual(report.head_hash, "0" * 64)


if __name__ == "__main__":
    unittest.main()
