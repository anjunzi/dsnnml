"""CLI for read-only verification of a prepared CPU wheelhouse."""

from __future__ import annotations

import argparse
import json
import typing as _typing
from pathlib import Path
from typing import Sequence

from dsnnml.service.wheelhouse import verify_wheelhouse
from dsnnml.service.wheelhouse_profiles import PROFILE_LOCKS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dsnnml-verify-wheelhouse",
        description="Recompute and verify every Linux/CPython 3.8 wheelhouse hash.",
    )
    parser.add_argument("--wheelhouse-dir", required=True, type=Path)
    parser.add_argument("--lock-file", required=True, type=Path)
    parser.add_argument("--feature", action="append", default=[], choices=tuple(PROFILE_LOCKS),
                        help="Expected optional runtime profile; not inferred from untrusted manifest.")
    return parser


def main(argv: _typing.Union[Sequence[str], None] = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = verify_wheelhouse(
        wheelhouse_dir=args.wheelhouse_dir,
        lock_file=args.lock_file,
        features=args.feature,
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
