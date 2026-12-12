"""CLI for preparing the reviewed Linux/CPython 3.8 CPU wheelhouse."""

from __future__ import annotations

import argparse
import json
import typing as _typing
from pathlib import Path
from typing import Sequence

from dsnnml.service.wheelhouse import prepare_wheelhouse
from dsnnml.service.wheelhouse_profiles import PROFILE_LOCKS


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dsnnml-prepare-wheelhouse",
        description="Download and hash the exact Linux/CPython 3.8 CPU wheels.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--lock-file", required=True, type=Path)
    parser.add_argument("--index-url", required=True)
    parser.add_argument("--pytorch-cpu-index-url", required=True)
    parser.add_argument("--feature", action="append", default=[], choices=tuple(PROFILE_LOCKS),
                        help="Optional runtime profile; repeat for distinct profiles. Default: baseline only.")
    return parser


def main(argv: _typing.Union[Sequence[str], None] = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = prepare_wheelhouse(
        output_dir=args.output_dir,
        lock_file=args.lock_file,
        index_url=args.index_url,
        pytorch_cpu_index_url=args.pytorch_cpu_index_url,
        features=args.feature,
    )
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
