"""Command-line entry point for the private remote-execution control plane."""

from __future__ import annotations

import argparse
import json
import typing as _typing
from pathlib import Path
from typing import Sequence

from dsnnml.service.remote_control_server import (
    build_remote_control_server,
    build_remote_control_ssl_context,
    load_remote_worker_authorizer,
)
from dsnnml.service.remote_execution_http import create_internal_remote_app
from dsnnml.service.remote_execution_repository import RemoteExecutionRepository
from dsnnml.service.remote_metrics import RemoteControlMetrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dsnnml-remote-control",
        description="Run the private DSNNML remote-execution mTLS listener.",
    )
    parser.add_argument("--jobs-dir", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8443, type=int)
    parser.add_argument("--server-certificate", required=True, type=Path)
    parser.add_argument("--server-private-key", required=True, type=Path)
    parser.add_argument("--client-ca-bundle", required=True, type=Path)
    parser.add_argument("--client-crl", type=Path)
    parser.add_argument("--worker-grants", required=True, type=Path)
    parser.add_argument("--server-private-key-password-file", type=Path)
    parser.add_argument("--minimum-certificate-days", default=7, type=int)
    parser.add_argument("--heartbeat-seconds", default=20, type=int)
    parser.add_argument(
        "--claim-poll-interval-seconds",
        default=0.1,
        type=float,
    )
    parser.add_argument("--limit-concurrency", default=256, type=int)
    parser.add_argument("--backlog", default=512, type=int)
    parser.add_argument(
        "--log-level",
        choices=("critical", "error", "warning", "info", "debug", "trace"),
        default="info",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate TLS and authorization files, print a safe report, then exit.",
    )
    return parser


def main(argv: _typing.Union[Sequence[str], None] = None) -> int:
    args = build_parser().parse_args(argv)
    password = _read_password(args.server_private_key_password_file)
    ssl_context, tls_report = build_remote_control_ssl_context(
        certificate=args.server_certificate,
        private_key=args.server_private_key,
        private_key_password=password,
        client_ca_bundle=args.client_ca_bundle,
        crl_file=args.client_crl,
        minimum_remaining_days=args.minimum_certificate_days,
    )
    authorizer, grant_report = load_remote_worker_authorizer(args.worker_grants)
    report = {
        "status": "valid",
        "listener": {"host": args.host, "port": args.port},
        "tls": tls_report.to_dict(),
        "authorization": grant_report,
        "remote_executor_registered": False,
    }
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    if args.check:
        return 0

    metrics = RemoteControlMetrics(
        server_certificate_not_after=tls_report.server_not_after,
        client_ca_earliest_expiry=tls_report.client_ca_earliest_expiry,
        crl_next_update=tls_report.crl_next_update,
    )
    repository = RemoteExecutionRepository(
        args.jobs_dir,
        replay_observer=metrics.record_replay,
    )
    app = create_internal_remote_app(
        repository,
        authorizer=authorizer,
        heartbeat_seconds=args.heartbeat_seconds,
        claim_poll_interval_seconds=args.claim_poll_interval_seconds,
        metrics=metrics,
        observer_identities=frozenset(grant_report["observer_identities"]),
    )
    server = build_remote_control_server(
        app,
        host=args.host,
        port=args.port,
        ssl_context=ssl_context,
        certificate=args.server_certificate,
        private_key=args.server_private_key,
        private_key_password=password,
        client_ca_bundle=args.client_ca_bundle,
        limit_concurrency=args.limit_concurrency,
        backlog=args.backlog,
        log_level=args.log_level,
    )
    server.run()
    return 0


def _read_password(path: _typing.Union[Path, None]) -> _typing.Union[str, None]:
    if path is None:
        return None
    if not path.is_file():
        raise FileNotFoundError(f"server private-key password file is not a file: {path}")
    password = path.read_text(encoding="utf-8").rstrip("\r\n")
    if not password:
        raise ValueError("server private-key password file is empty")
    return password


if __name__ == "__main__":
    raise SystemExit(main())
