"""Standard-library ThreadingHTTPServer exposing squash court ranking JSON API routes."""

from __future__ import annotations

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from squash_court_rank.pipeline import PROJECT_ROOT, SquashRankingPipeline
from squash_court_rank.squash_policy_vault import PolicyCycleError, StalePolicyVersionError

ROUTE_CATALOG: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness, storage mode, and active policy hash"},
    {"method": "GET", "path": "/routes", "summary": "Machine-readable HTTP route inventory"},
    {"method": "GET", "path": "/api/policy/active", "summary": "Fetch active squash ranking policy"},
    {"method": "POST", "path": "/api/policy/publish", "summary": "Publish new policy with optimistic lock"},
    {"method": "POST", "path": "/api/policy/rollback", "summary": "Rollback active policy to prior version"},
    {"method": "POST", "path": "/api/rank/slate", "summary": "Run full fine-rank, scatter, dehumid & ledger pipeline"},
    {"method": "POST", "path": "/api/rank/batch-check", "summary": "Verify batch=1 vs padded batch=N invariance"},
    {"method": "GET", "path": "/api/ledger/verify", "summary": "Verify SHA-256 hash-chained ranking ledger"},
    {"method": "POST", "path": "/api/ledger/export", "summary": "Atomically export verified ledger JSON"},
    {"method": "POST", "path": "/api/eval/run", "summary": "Run offline NDCG@k, ILD, and compliance suite"},
]


class SquashRankHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying an isolated SquashRankingPipeline instance."""

    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], pipeline: SquashRankingPipeline) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, SquashRankRequestHandler)


class SquashRankRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP handler with strict validation and clean 400/409 responses."""

    server_version = "SquashCourtRank/0.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: Any) -> None:
        encoded = (json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise ValueError("Missing Content-Length header")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length <= 0 or length > 2_097_152:
            raise ValueError("Request body size out of bounds (1..2097152 bytes)")
        raw_bytes = self.rfile.read(length)
        try:
            decoded = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Malformed JSON body: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ValueError("JSON body must be an object")
        return decoded

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        pipeline: SquashRankingPipeline = self.server.pipeline  # type: ignore[attr-defined]

        if path == "/healthz":
            policy = pipeline.active_policy()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "squash_court_rank",
                    "storage_mode": pipeline.store.storage_mode,
                    "policy_id": policy.policy_id,
                    "policy_version": policy.version,
                    "config_hash": policy.config_hash,
                },
            )
            return

        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": ROUTE_CATALOG})
            return

        if path == "/api/policy/active":
            self._send_json(HTTPStatus.OK, pipeline.active_policy().to_dict())
            return

        if path == "/api/ledger/verify":
            self._send_json(HTTPStatus.OK, pipeline.ledger.verify_chain().to_dict())
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown GET route: {path}", "code": "NOT_FOUND"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        pipeline: SquashRankingPipeline = self.server.pipeline  # type: ignore[attr-defined]

        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": "BAD_REQUEST"})
            return

        try:
            if path == "/api/rank/slate":
                record_ledger = bool(body.get("record_ledger", True))
                result = pipeline.rank_booking_request(body, record_ledger=record_ledger)
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/rank/batch-check":
                requests = body.get("requests")
                if not isinstance(requests, list) or not requests:
                    raise ValueError("requests must be a non-empty list")
                self._send_json(HTTPStatus.OK, pipeline.check_batch_invariance(requests))
                return

            if path == "/api/policy/publish":
                expected_ver = body.get("expected_version")
                new_pol = body.get("policy")
                if expected_ver is None or not isinstance(new_pol, dict):
                    raise ValueError("expected_version (int) and policy (object) are required")
                new_ver = body.get("new_version")
                receipt = pipeline.publish_policy(
                    new_policy=new_pol,
                    expected_version=int(expected_ver),
                    new_version=int(new_ver) if new_ver is not None else None,
                )
                self._send_json(HTTPStatus.OK, receipt)
                return

            if path == "/api/policy/rollback":
                policy_id = str(body.get("policy_id", "")).strip()
                expected_ver = body.get("expected_version")
                target_ver = body.get("target_version")
                if not policy_id or expected_ver is None or target_ver is None:
                    raise ValueError("policy_id, expected_version, and target_version are required")
                receipt = pipeline.rollback_policy(
                    policy_id=policy_id,
                    expected_version=int(expected_ver),
                    target_version=int(target_ver),
                )
                self._send_json(HTTPStatus.OK, receipt)
                return

            if path == "/api/ledger/export":
                out_path = str(body.get("output_path", "")).strip()
                if not out_path:
                    raise ValueError("output_path is required")
                receipt = pipeline.ledger.export_json_atomic(out_path)
                self._send_json(HTTPStatus.OK, receipt.to_dict())
                return

            if path == "/api/eval/run":
                if "cases" in body:
                    bench = body
                else:
                    bench = json.loads((PROJECT_ROOT / "sample_data" / "squash_eval_bench.json").read_text(encoding="utf-8"))
                self._send_json(HTTPStatus.OK, pipeline.run_eval_bench(bench))
                return

        except StalePolicyVersionError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc), "code": "STALE_VERSION"})
            return
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc), "code": "NOT_FOUND"})
            return
        except (PolicyCycleError, ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc), "code": "BAD_REQUEST"})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown POST route: {path}", "code": "NOT_FOUND"})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: str | None = None,
) -> SquashRankHTTPServer:
    pipeline = SquashRankingPipeline(db_path=db_path)
    return SquashRankHTTPServer((host, port), pipeline)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SquashCourtRank HTTP server")
    parser.add_argument("--host", default=os.environ.get("SQUASH_HTTP_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("SQUASH_HTTP_PORT", "8000")))
    parser.add_argument("--db-path", default=None)
    args = parser.parse_args()
    srv = create_server(host=args.host, port=args.port, db_path=args.db_path)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
