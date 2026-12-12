"""CLI for prevalidating and sealing one R4.4 production evidence bundle."""

from __future__ import annotations

import argparse
import json
import typing as _typing
from pathlib import Path
from typing import Sequence

from dsnnml.service.remote_evidence_record import load_json_object
from dsnnml.service.remote_production_review import seal_remote_production_review


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dsnnml-remote-production-review",
        description=(
            "Prevalidate and seal an R4.4 evidence manifest and production gate report; "
            "does not execute drills or enable remote."
        ),
    )
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--fault-gate", required=True, type=Path)
    parser.add_argument("--record", required=True, action="append", type=Path)
    parser.add_argument("--manifest-output", required=True, type=Path)
    parser.add_argument("--gate-output", required=True, type=Path)
    return parser


def main(argv: _typing.Union[Sequence[str], None] = None) -> int:
    args = build_parser().parse_args(argv)
    manifest, gate = seal_remote_production_review(
        plan=load_json_object(args.plan, "target evidence plan"),
        preflight_path=args.preflight,
        fault_gate_path=args.fault_gate,
        record_paths=args.record,
        manifest_output=args.manifest_output,
        gate_output=args.gate_output,
    )
    print(
        json.dumps(
            {
                "manifest": str(args.manifest_output),
                "production_gate": str(args.gate_output),
                "passed": gate["passed"],
                "failed_scenarios": [
                    row["scenario_id"] for row in manifest["scenarios"] if not row["passed"]
                ],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0 if gate["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
