"""CLI for assembling an immutable R4.4 target evidence manifest."""

from __future__ import annotations

import argparse
import json
import typing as _typing
from pathlib import Path
from typing import Sequence

from dsnnml.service.docker_isolation_cli import write_new_json
from dsnnml.service.remote_evidence_manifest import build_target_evidence_manifest
from dsnnml.service.remote_evidence_record import load_json_object


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dsnnml-remote-evidence-manifest",
        description="Assemble and hash a complete R4.4 target evidence manifest.",
    )
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--preflight", required=True, type=Path)
    parser.add_argument("--fault-gate", required=True, type=Path)
    parser.add_argument("--record", required=True, action="append", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: _typing.Union[Sequence[str], None] = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = build_target_evidence_manifest(
        bundle_dir=args.output.parent,
        plan=load_json_object(args.plan, "target evidence plan"),
        preflight_path=args.preflight,
        fault_gate_path=args.fault_gate,
        record_paths=args.record,
    )
    write_new_json(args.output, manifest)
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0 if all(row["passed"] for row in manifest["scenarios"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
