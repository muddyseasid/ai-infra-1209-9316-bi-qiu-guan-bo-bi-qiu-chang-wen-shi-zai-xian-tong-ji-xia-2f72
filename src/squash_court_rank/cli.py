"""Structured JSON CLI for squash court ranking, degraded diagnostics, policy vault, and ledger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from squash_court_rank.pipeline import PROJECT_ROOT, SquashRankingPipeline


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="squash-court-rank",
        description="Squash glass-court fine ranker, wall-speed diversity scatter, and dehumidification reranker",
    )
    parser.add_argument("--db-path", default=None, help="Optional SQLite vault path")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run normal squash club booking pipeline on sample_data/club_booking_normal.json")
    sub.add_parser("degraded", help="Run degraded telemetry & boundary maintenance scenario")
    sub.add_parser("eval", help="Run offline NDCG@k / ILD / window compliance evaluation bench")
    sub.add_parser("calibrate", help="Run temperature scaling ECE calibration check on seed probes")
    sub.add_parser("policy-status", help="Inspect active squash ranking policy snapshot")

    pub = sub.add_parser("policy-publish", help="Publish a new policy JSON with optimistic locking")
    pub.add_argument("--policy-file", required=True, help="Path to new policy JSON")
    pub.add_argument("--expected-version", required=True, type=int, help="Current active policy version")
    pub.add_argument("--new-version", type=int, default=None, help="Optional explicit next version")

    sub.add_parser("ledger-verify", help="Verify SHA-256 hash chain integrity of ranking ledger")
    exp = sub.add_parser("ledger-export", help="Atomically export verified ledger JSON")
    exp.add_argument("--out", required=True, help="Destination JSON file path")

    return parser


def execute_cli(argv: Sequence[str] | None = None) -> tuple[int, dict[str, Any]]:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    pipeline = SquashRankingPipeline(db_path=args.db_path)

    if args.command == "demo":
        payload = _load_json(PROJECT_ROOT / "sample_data" / "club_booking_normal.json")
        return 0, pipeline.rank_booking_request(payload, record_ledger=True)

    if args.command == "degraded":
        payload = _load_json(PROJECT_ROOT / "sample_data" / "court_sensor_degraded.json")
        return 0, pipeline.rank_booking_request(payload, record_ledger=True)

    if args.command == "eval":
        bench = _load_json(PROJECT_ROOT / "sample_data" / "squash_eval_bench.json")
        return 0, pipeline.run_eval_bench(bench)

    if args.command == "calibrate":
        return 0, pipeline.run_calibration_check()

    if args.command == "policy-status":
        return 0, pipeline.active_policy().to_dict()

    if args.command == "policy-publish":
        new_pol = _load_json(Path(args.policy_file))
        receipt = pipeline.publish_policy(
            new_policy=new_pol,
            expected_version=args.expected_version,
            new_version=args.new_version,
        )
        return 0, receipt

    if args.command == "ledger-verify":
        return 0, pipeline.ledger.verify_chain().to_dict()

    if args.command == "ledger-export":
        receipt = pipeline.ledger.export_json_atomic(args.out)
        return 0, receipt.to_dict()

    return 2, {"error": f"Unknown command: {args.command}"}


def main(argv: Sequence[str] | None = None) -> int:
    code, result = execute_cli(argv)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
