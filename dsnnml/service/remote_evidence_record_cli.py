"""CLI for creating immutable R4.4 target evidence records."""

from __future__ import annotations

import argparse
import json
import typing as _typing
from pathlib import Path
from typing import Sequence

from dsnnml.service.docker_isolation_cli import write_new_json
from dsnnml.service.remote_evidence_record import (
    TARGET_EVIDENCE_KINDS,
    build_target_evidence_record,
    load_json_object,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dsnnml-remote-evidence-record",
        description="Create one structured, immutable R4.4 target evidence record.",
    )
    parser.add_argument("--environment", required=True)
    parser.add_argument("--code-version", required=True)
    parser.add_argument("--scenario-id", required=True, choices=tuple(TARGET_EVIDENCE_KINDS))
    parser.add_argument(
        "--kind",
        required=True,
        choices=tuple(sorted(set().union(*TARGET_EVIDENCE_KINDS.values()))),
    )
    parser.add_argument("--observed-at", required=True)
    outcome = parser.add_mutually_exclusive_group(required=True)
    outcome.add_argument("--passed", action="store_true")
    outcome.add_argument("--failed", action="store_true")
    parser.add_argument("--producer-tool", required=True)
    parser.add_argument("--producer-version", required=True)
    parser.add_argument("--producer-command", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--observations", required=True, type=Path)
    parser.add_argument("--attachment", action="append", default=[], type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: _typing.Union[Sequence[str], None] = None) -> int:
    args = build_parser().parse_args(argv)
    observations = load_json_object(args.observations, "target evidence observations")
    record = build_target_evidence_record(
        bundle_dir=args.output.parent,
        environment=args.environment,
        code_version=args.code_version,
        scenario_id=args.scenario_id,
        kind=args.kind,
        observed_at=args.observed_at,
        passed=args.passed and not args.failed,
        producer={
            "tool": args.producer_tool,
            "version": args.producer_version,
            "command": args.producer_command,
        },
        summary=args.summary,
        observations=observations,
        attachment_paths=args.attachment,
    )
    write_new_json(args.output, record)
    print(json.dumps(record, ensure_ascii=False, sort_keys=True))
    return 0 if record["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
