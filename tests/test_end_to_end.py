"""End-to-end integration tests covering CLI, live HTTP server, invalidation, and DB fallback."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from squash_court_rank.cli import execute_cli
from squash_court_rank.pipeline import PROJECT_ROOT, SquashRankingPipeline
from squash_court_rank.server import create_server


class TestEndToEndPipeline(unittest.TestCase):
    """Covers CLI demo/degraded, live HTTP routes, HTTP 400 validation, cache sync, and DB fallback."""

    def test_cli_demo_produces_diverse_compliant_slate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "cli_demo.sqlite")
            code, res = execute_cli(["--db-path", db_path, "demo"])
            self.assertEqual(code, 0)
            self.assertEqual(res["request_id"], "REQ-20261207-001")
            self.assertGreaterEqual(len(res["dehumid_rerank"]["final_slate"]), 4)
            self.assertEqual(res["diversity_mixing"]["quota_plan"]["conserved_sum"], 6)
            self.assertIsNotNone(res["ledger_entry"])

    def test_cli_degraded_isolates_corrupt_ood_and_overlapping_courts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "cli_deg.sqlite")
            code, res = execute_cli(["--db-path", db_path, "degraded"])
            self.assertEqual(code, 0)
            self.assertEqual(res["intake"]["rejected_count"], 1)
            ood_ids = {c["court_id"] for c in res["safety_ranking"]["ood_courts"]}
            self.assertIn("GL-SPIKE-01", ood_ids)
            self.assertIn("GL-NEG-LOGIT-04", ood_ids)
            excl_ids = {c["court_id"] for c in res["dehumid_rerank"]["excluded_courts"]}
            self.assertIn("GL-OVERLAP-03", excl_ids)
            final_ids = {c["court_id"] for c in res["dehumid_rerank"]["final_slate"]}
            self.assertIn("GL-BOUNDARY-02", final_ids)

    def test_live_http_server_health_routes_rank_and_bad_request(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srv = create_server(host="127.0.0.1", port=0, db_path=str(Path(tmp) / "http.sqlite"))
            port = srv.server_address[1]
            thread = threading.Thread(target=srv.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(health["status"], "ok")

                with urllib.request.urlopen(f"http://127.0.0.1:{port}/routes", timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    routes = json.loads(resp.read().decode("utf-8"))["routes"]
                    self.assertTrue(any(r["path"] == "/api/rank/slate" for r in routes))

                normal_req = (PROJECT_ROOT / "sample_data" / "club_booking_normal.json").read_bytes()
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/rank/slate",
                    data=normal_req,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3) as resp:
                    self.assertEqual(resp.status, 200)
                    ranked = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(ranked["policy_version"], 1)

                bad_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/rank/slate",
                    data=b"{not-valid-json",
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_req, timeout=3)
                self.assertEqual(ctx.exception.code, 400)
                err_body = json.loads(ctx.exception.read().decode("utf-8"))
                self.assertEqual(err_body["code"], "BAD_REQUEST")
            finally:
                srv.shutdown()
                srv.server_close()
                thread.join(timeout=2)

    def test_policy_publish_invalidates_downstream_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = SquashRankingPipeline(db_path=Path(tmp) / "sync.sqlite")
            v1 = pipe.active_policy()
            ranker_builds_before = pipe.safety_ranker.cache_rebuild_count
            dehumid_builds_before = pipe.dehumid_rerank.cache_rebuild_count
            ledger_inv_before = pipe.ledger.invalidation_count

            new_pol = v1.to_payload()
            new_pol["temperature_scale"] = 1.65
            new_pol["wall_speed_quotas"] = {"slow_high_grip": 0.5, "medium_tour": 0.25, "fast_slick": 0.25}
            new_pol["global_dehumid_windows"] = [
                {
                    "window_id": "HVAC-LIVE-99",
                    "court_wing": "main_hall",
                    "start_utc": "2026-12-07T14:00:00Z",
                    "end_utc": "2026-12-07T14:30:00Z",
                    "reason": "emergency_condensation_purge",
                }
            ]
            receipt = pipe.publish_policy(new_pol, expected_version=v1.version)
            self.assertEqual(receipt["active_version"], 2)
            self.assertEqual(pipe.safety_ranker.cache_rebuild_count, ranker_builds_before + 1)
            self.assertEqual(pipe.dehumid_rerank.cache_rebuild_count, dehumid_builds_before + 1)
            self.assertEqual(pipe.ledger.invalidation_count, ledger_inv_before + 1)
            self.assertEqual(pipe.safety_ranker.active_config.config_hash, receipt["config_hash"])
            self.assertEqual(pipe.dehumid_rerank.active_config.config_hash, receipt["config_hash"])
            self.assertEqual(pipe.ledger.active_config_hash, receipt["config_hash"])

            normal = json.loads((PROJECT_ROOT / "sample_data" / "club_booking_normal.json").read_text(encoding="utf-8"))
            res = pipe.rank_booking_request(normal)
            self.assertEqual(res["config_hash"], receipt["config_hash"])
            excluded_ids = {e["court_id"] for e in res["dehumid_rerank"]["excluded_courts"]}
            self.assertIn("GL-TOUR-02", excluded_ids)

    def test_unwritable_db_path_falls_back_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "regular_file_blocker"
            blocker.write_text("not a directory", encoding="utf-8")
            impossible_db = blocker / "nested.sqlite"

            pipe = SquashRankingPipeline(db_path=impossible_db)
            self.assertEqual(pipe.store.storage_mode, "memory_fallback")
            normal = json.loads((PROJECT_ROOT / "sample_data" / "club_booking_normal.json").read_text(encoding="utf-8"))
            res = pipe.rank_booking_request(normal)
            self.assertEqual(res["storage_mode"], "memory_fallback")
            self.assertTrue(pipe.ledger.verify_chain().valid)

    def test_pipeline_batch_invariance_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = SquashRankingPipeline(db_path=Path(tmp) / "batch.sqlite")
            normal = json.loads((PROJECT_ROOT / "sample_data" / "club_booking_normal.json").read_text(encoding="utf-8"))
            degraded = json.loads((PROJECT_ROOT / "sample_data" / "court_sensor_degraded.json").read_text(encoding="utf-8"))
            report = pipe.check_batch_invariance([normal, degraded])
            self.assertTrue(report["batch_invariant"])
            self.assertLess(report["max_abs_diff"], 1e-6)


if __name__ == "__main__":
    unittest.main()
