"""Command-line entry point for the local R4.4 remote fault gate."""

from __future__ import annotations

import argparse
import json
import typing as _typing
from pathlib import Path
from typing import Sequence

from dsnnml.service.remote_fault_gate import run_remote_fault_gate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dsnnml-remote-fault-gate",
        description="Run isolated deterministic R4.4 D1-D4 fault scenarios.",
    )
    parser.add_argument("--jobs-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    return parser


def main(argv: _typing.Union[Sequence[str], None] = None) -> int:
    args = build_parser().parse_args(argv)
    report = run_remote_fault_gate(args.jobs_dir)
    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
