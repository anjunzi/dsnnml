"""CLI for read-only verification of a prepared CPU wheelhouse."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from dsnnml.service.wheelhouse import verify_wheelhouse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dsnnml-verify-wheelhouse",
        description="Recompute and verify every Linux/CPython 3.8 wheelhouse hash.",
    )
    parser.add_argument("--wheelhouse-dir", required=True, type=Path)
    parser.add_argument("--lock-file", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = verify_wheelhouse(
        wheelhouse_dir=args.wheelhouse_dir,
        lock_file=args.lock_file,
    )
    print(
        json.dumps(
            {
                "verified": True,
                "file_count": manifest["file_count"],
                "aggregate_sha256": manifest["aggregate_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
