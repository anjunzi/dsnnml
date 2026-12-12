"""Local operator entry point for fail-closed remote lease reconciliation."""

from __future__ import annotations

import argparse
import json
import typing as _typing
from datetime import datetime
from pathlib import Path
from typing import Sequence

from dsnnml.service.remote_execution_repository import RemoteExecutionRepository
from dsnnml.service.remote_recovery import (
    RemoteLeaseReconciler,
    load_command_isolation_verifier,
    load_isolation_evidence,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dsnnml-remote-reconcile",
        description="Inspect or reconcile expired remote leases after Worker isolation.",
    )
    parser.add_argument("--jobs-dir", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--isolation-evidence",
        type=Path,
        help="Operator-produced static evidence snapshot.",
    )
    source.add_argument(
        "--isolation-adapter",
        type=Path,
        help="Deployment-owned executable adapter configuration.",
    )
    parser.add_argument(
        "--observed-at",
        help="Optional timezone-aware ISO-8601 cutoff; defaults to current UTC time.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write REMOTE_WORKER_LOST terminal states; default is read-only dry-run.",
    )
    return parser


def main(argv: _typing.Union[Sequence[str], None] = None) -> int:
    args = build_parser().parse_args(argv)
    database = args.jobs_dir / "remote_control_plane.sqlite3"
    if not database.is_file():
        raise FileNotFoundError(f"remote control ledger is not a file: {database}")
    observed_at = _parse_optional_timestamp(args.observed_at)
    repository = RemoteExecutionRepository(args.jobs_dir)
    verifier = (
        load_command_isolation_verifier(args.isolation_adapter)
        if args.isolation_adapter is not None
        else load_isolation_evidence(args.isolation_evidence)
    )
    report = RemoteLeaseReconciler(repository, verifier).reconcile(
        observed_at=observed_at,
        apply=args.apply,
    )
    print(json.dumps(report.to_dict(), ensure_ascii=False, sort_keys=True))
    return 0


def _parse_optional_timestamp(value: _typing.Union[str, None]) -> _typing.Union[datetime, None]:
    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("observed-at must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError("observed-at must include a timezone")
    return parsed


if __name__ == "__main__":
    raise SystemExit(main())
