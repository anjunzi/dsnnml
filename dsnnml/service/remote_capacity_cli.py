"""Command-line entry point for the R4.4 remote capacity gate."""

from __future__ import annotations

import argparse
import json
import typing as _typing
from pathlib import Path
from typing import Sequence

from dsnnml.service.remote_capacity_gate import (
    RemoteCapacityGateConfig,
    run_remote_capacity_gate,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dsnnml-remote-capacity-gate",
        description="Run the isolated R4.4 SQLite Worker/claim/status capacity gate.",
    )
    parser.add_argument("--jobs-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--workers", default=64, type=int)
    parser.add_argument("--concurrent-attempts", default=32, type=int)
    parser.add_argument("--queued-attempts", default=1000, type=int)
    parser.add_argument("--operations-per-second", default=20, type=int)
    parser.add_argument("--duration-seconds", default=300.0, type=float)
    return parser


def main(argv: _typing.Union[Sequence[str], None] = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_remote_capacity_gate(
        RemoteCapacityGateConfig(
            jobs_dir=args.jobs_dir,
            worker_count=args.workers,
            concurrent_attempts=args.concurrent_attempts,
            queued_attempts=args.queued_attempts,
            operations_per_second=args.operations_per_second,
            duration_seconds=args.duration_seconds,
        )
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
