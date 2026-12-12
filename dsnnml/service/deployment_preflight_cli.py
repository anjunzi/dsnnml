"""CLI for the read-only Ubuntu/Docker production preflight."""

from __future__ import annotations

import argparse
import json
import typing as _typing
from pathlib import Path
from typing import Sequence

from dsnnml.service.deployment_preflight import (
    DeploymentHostProbe,
    DeploymentPreflight,
    load_deployment_preflight_config,
)
from dsnnml.service.docker_isolation_cli import write_new_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dsnnml-deployment-preflight",
        description="Read and validate the Ubuntu/Docker production environment.",
    )
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--mode",
        choices=("production", "wsl-prevalidation"),
        default="production",
        help="Production rejects WSL; wsl-prevalidation emits non-production evidence.",
    )
    return parser


def main(argv: _typing.Union[Sequence[str], None] = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_deployment_preflight_config(args.config)
    snapshot = DeploymentHostProbe().capture(config)
    report = DeploymentPreflight().evaluate(config, snapshot, mode=args.mode)
    payload = report.to_dict()
    write_new_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0 if report.passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
