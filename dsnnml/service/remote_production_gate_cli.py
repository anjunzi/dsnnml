"""CLI for the fail-closed R4.4 production readiness gate."""

from __future__ import annotations

import argparse
import json
import typing as _typing
from pathlib import Path
from typing import Sequence

from dsnnml.service.docker_isolation_cli import write_new_json
from dsnnml.service.remote_production_gate import build_remote_production_gate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dsnnml-remote-production-gate",
        description="Validate preflight, D1-D6, and target Docker isolation evidence.",
    )
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--fault-gate", required=True, type=Path)
    parser.add_argument("--target-evidence", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: _typing.Union[Sequence[str], None] = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_remote_production_gate(
        args.preflight,
        args.fault_gate,
        args.target_evidence,
    )
    write_new_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
