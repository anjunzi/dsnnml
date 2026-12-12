"""Host-side operator CLI for labelled Docker Worker isolation."""

from __future__ import annotations

import argparse
import json
import os
import typing as _typing
import uuid
from pathlib import Path
from typing import Any, Sequence

from dsnnml.service.docker_isolation import (
    DockerWorkerIsolation,
    load_docker_isolation_config,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dsnnml-docker-isolation",
        description="Query or isolate one protected DSNNML Worker container.",
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--worker-id", required=True)
    subcommands = parser.add_subparsers(dest="action", required=True)
    subcommands.add_parser("query", help="Read Docker state without changing it.")
    isolate = subcommands.add_parser("isolate", help="Stop one matching Worker container.")
    isolate.add_argument(
        "--apply",
        action="store_true",
        help="Actually stop the container; default is a read-only preview.",
    )
    isolate.add_argument(
        "--output",
        type=Path,
        help="New evidence snapshot path; required together with --apply.",
    )
    return parser


def main(argv: _typing.Union[Sequence[str], None] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.action == "isolate" and args.apply != (args.output is not None):
        raise ValueError("--apply and --output must be provided together")
    isolation = DockerWorkerIsolation(load_docker_isolation_config(args.config))
    result = (
        isolation.query(args.worker_id)
        if args.action == "query"
        else isolation.isolate(args.worker_id, apply=args.apply)
    )
    if args.action == "isolate" and args.apply:
        write_new_json(args.output, result.evidence_snapshot())
    print(json.dumps(result.adapter_response(), ensure_ascii=False, sort_keys=True))
    return 0


def write_new_json(path: Path, payload: _typing.Dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite isolation evidence: {path}")
    if not path.parent.is_dir():
        raise FileNotFoundError(f"isolation evidence directory does not exist: {path.parent}")
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
