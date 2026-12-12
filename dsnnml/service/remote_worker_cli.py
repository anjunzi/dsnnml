"""Command-line entry point for the independent production remote Worker."""

from __future__ import annotations

import argparse
import signal
import threading
import typing as _typing
from pathlib import Path
from typing import Sequence

from dsnnml.service.remote_artifact_materializer import RemoteArtifactMaterializer
from dsnnml.service.remote_artifact_store import HTTPSRemoteArtifactStore
from dsnnml.service.remote_execution_client import RemoteExecutionHTTPClient
from dsnnml.service.remote_worker import (
    ProductionRemoteWorker,
    ProductionRemoteWorkerConfig,
)
from dsnnml.service.remote_worker_repository import RemoteWorkerReceiptRepository
from dsnnml.service.runner import build_production_node_runner_registry


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dsnnml-remote-worker",
        description="Run one recoverable DSNNML remote node Worker.",
    )
    parser.add_argument("--control-url", required=True)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--runtime-version", required=True)
    parser.add_argument("--state-dir", required=True, type=Path)
    parser.add_argument("--workspace-dir", required=True, type=Path)
    parser.add_argument("--control-ca-bundle", required=True, type=Path)
    parser.add_argument("--control-certificate", required=True, type=Path)
    parser.add_argument("--control-private-key", required=True, type=Path)
    parser.add_argument(
        "--artifact-origin",
        required=True,
        action="append",
        help="Allowlisted HTTPS object-gateway origin; repeat as needed.",
    )
    parser.add_argument("--artifact-ca-bundle", required=True, type=Path)
    parser.add_argument("--artifact-certificate", type=Path)
    parser.add_argument("--artifact-private-key", type=Path)
    parser.add_argument(
        "--capability",
        required=True,
        action="append",
        help="Production component name; repeat for multiple capabilities.",
    )
    parser.add_argument("--cpu-cores", required=True, type=int)
    parser.add_argument("--memory-mb", required=True, type=int)
    parser.add_argument("--accelerator-kind", default="")
    parser.add_argument("--accelerator-count", default=0, type=int)
    parser.add_argument("--claim-wait-seconds", default=20, type=int)
    parser.add_argument("--claim-seconds", default=10, type=int)
    parser.add_argument("--cancel-grace-seconds", default=30.0, type=float)
    parser.add_argument("--reconnect-delay-seconds", default=2.0, type=float)
    parser.add_argument(
        "--max-input-bytes",
        default=100 * 1024 * 1024 * 1024,
        type=int,
    )
    return parser


def main(argv: _typing.Union[Sequence[str], None] = None) -> int:
    args = build_parser().parse_args(argv)
    stop_event = threading.Event()

    def request_stop(_signum, _frame) -> None:
        stop_event.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    client = RemoteExecutionHTTPClient(
        args.control_url,
        worker_id=args.worker_id,
        ca_bundle=args.control_ca_bundle,
        certificate=args.control_certificate,
        private_key=args.control_private_key,
    )
    store = HTTPSRemoteArtifactStore(
        allowed_origins=tuple(args.artifact_origin),
        ca_bundle=args.artifact_ca_bundle,
        certificate=args.artifact_certificate,
        private_key=args.artifact_private_key,
    )
    try:
        receipts = RemoteWorkerReceiptRepository(
            args.state_dir,
            worker_id=args.worker_id,
        )
        materializer = RemoteArtifactMaterializer(
            args.workspace_dir,
            store,
            max_input_bytes=args.max_input_bytes,
        )
        worker = ProductionRemoteWorker(
            client,
            receipts,
            materializer,
            build_production_node_runner_registry,
            ProductionRemoteWorkerConfig(
                runtime_version=args.runtime_version,
                capabilities=tuple(args.capability),
                cpu_cores=args.cpu_cores,
                memory_mb=args.memory_mb,
                accelerator_kind=args.accelerator_kind,
                accelerator_count=args.accelerator_count,
                claim_wait_seconds=args.claim_wait_seconds,
                claim_seconds=args.claim_seconds,
                cancel_grace_seconds=args.cancel_grace_seconds,
                reconnect_delay_seconds=args.reconnect_delay_seconds,
            ),
        )
        worker.run_forever(stop_event)
    finally:
        store.close()
        client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
