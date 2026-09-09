# ruff: noqa: E402, I001
"""Verify the offline Transformer sample in-process or through isolated loopback HTTP."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import socket
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import numpy as np
import onnx
import onnxruntime as ort
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.process_tree import (
    close_windows_job,
    create_windows_job,
    isolate_current_process_group,
    terminate_process_tree,
)

DEFAULT_REQUEST = (
    ROOT / "sample_data/minimal_transformer_anomaly/production_order.local.json"
)


def _serve_http(listener, jobs_dir, timeout, start_event, stop_event) -> None:
    """Spawn-safe server entry point; every worker belongs to this smoke only."""
    import uvicorn

    isolate_current_process_group()
    start_event.wait()
    app = create_app(
        jobs_dir=jobs_dir, max_workers=1, execution_mode="process",
        cancel_grace_seconds=2.0, run_timeout_seconds=timeout,
    )
    server = uvicorn.Server(uvicorn.Config(
        app, host="127.0.0.1", port=listener.getsockname()[1],
        log_level="error", access_log=False, lifespan="on", timeout_graceful_shutdown=5,
    ))

    def stop_when_requested():
        stop_event.wait()
        server.should_exit = True

    threading.Thread(target=stop_when_requested, daemon=True).start()
    server.run(sockets=[listener])


@contextmanager
def _smoke_client(jobs_dir: Path, timeout: float, transport: str):
    if transport == "in-process":
        with TestClient(create_app(jobs_dir=jobs_dir, max_workers=1)) as client:
            yield client, {"transport": transport}
        return

    context = multiprocessing.get_context("spawn")
    start_event, stop_event = context.Event(), context.Event()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        # Keep this socket reserved until the child is stopped. Closing a probe
        # socket before starting uvicorn would allow another process to take it.
        if os.name == "nt":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(128)
        service_url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        process = context.Process(
            target=_serve_http, name="dsnnml-anomaly-smoke-http",
            args=(listener, str(jobs_dir), timeout, start_event, stop_event),
        )
        windows_job = None
        containment_error = ""
        try:
            process.start()
            windows_job, containment_error = create_windows_job(process)
            if containment_error:
                raise RuntimeError(f"cannot contain smoke server: {containment_error}")
            start_event.set()
            with httpx.Client(
                base_url=service_url, trust_env=False,
                timeout=httpx.Timeout(min(10.0, max(1.0, timeout))),
            ) as client:
                ready_deadline = time.monotonic() + min(timeout, 30.0)
                while True:
                    if not process.is_alive():
                        raise RuntimeError(f"smoke HTTP server exited: {process.exitcode}")
                    try:
                        ready = client.get("/health", timeout=0.5)
                        ready.raise_for_status()
                        break
                    except httpx.TransportError:
                        if time.monotonic() >= ready_deadline:
                            raise TimeoutError("smoke HTTP server did not become ready")
                        time.sleep(0.05)
                yield client, {
                    "transport": "http", "service_url": service_url,
                    "service_pid": process.pid,
                }
        finally:
            stop_event.set()
            try:
                if process.pid is not None:
                    # The lifespan first cancels any remaining owned Run.
                    # Never terminate an unrelated process by name or port.
                    process.join(timeout=10.0)
                    if process.is_alive():
                        terminate_process_tree(
                            process, reason="anomaly_smoke_shutdown_timeout",
                            windows_job_handle=windows_job,
                            containment_error=containment_error,
                        )
            finally:
                if windows_job is not None:
                    close_windows_job(windows_job)
            if process.pid is not None and process.is_alive():
                process.join(timeout=2.0)
                if process.is_alive():
                    raise RuntimeError("smoke server failed to stop")
            process.close()


def verify(
    request_path: Path, jobs_dir: Path, timeout: float, device: str = "cpu", *,
    transport: str = "in-process",
) -> dict:
    if transport not in {"in-process", "http"}:
        raise ValueError("transport must be in-process or http")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite positive number")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    request["device"] = device
    graph = request["recipe_snapshot"]
    node = graph["nodes"][0]
    artifact = request["data_bindings"][node["node_id"] + ".training_data"]
    with _smoke_client(jobs_dir, timeout, transport) as (client, transport_info):
        preflight = client.post("/datasets/validate", json={
            "contract_id": "window-anomaly-v1", "artifact": artifact,
            "parameters": node["parameters"],
        })
        preflight.raise_for_status()
        if not preflight.json()["valid"]:
            raise RuntimeError(f"dataset preflight failed: {preflight.json()}")
        validation = client.post("/model-graphs/validate", json={"graph": graph})
        validation.raise_for_status()
        capability = validation.json().get("delivery_capability", {})
        if capability.get("delivery_type") != "offline_anomaly_detector":
            raise RuntimeError(f"unexpected graph validation: {validation.json()}")
        submit = client.post("/production-orders", json=request)
        submit.raise_for_status()
        reference = submit.json()
        job_id = reference["job_id"]
        deadline = time.monotonic() + timeout
        while True:
            response = client.get(f"/jobs/{job_id}")
            response.raise_for_status()
            info = response.json()
            if info["status"] in {"succeeded", "failed", "canceled"}:
                break
            if time.monotonic() >= deadline:
                client.post(f"/jobs/{job_id}/cancel", json={"reason": "smoke timeout"})
                raise TimeoutError(job_id)
            time.sleep(0.2)
        if info["status"] != "succeeded":
            raise RuntimeError(f"anomaly training failed: {info.get('error')}")
        stages = client.get(f"/jobs/{job_id}/stages").json()
        card_response = client.get(f"/jobs/{job_id}/card")
        card_response.raise_for_status()
        card = card_response.json()
        model = client.get(f"/jobs/{job_id}/model")
        model.raise_for_status()
        onnx.checker.check_model(onnx.load_from_string(model.content))
        source = ArtifactRef.from_value(artifact).local_path()
        with np.load(source, allow_pickle=False) as archive:
            windows = archive["test_windows"].astype(np.float32)
        session = ort.InferenceSession(model.content, providers=["CPUExecutionProvider"])
        output = session.run(None, {"windows": windows.reshape(len(windows), -1)})[0]
        if output.shape != (len(windows), 2) or not np.isfinite(output).all():
            raise RuntimeError("invalid detector output")
        if not np.array_equal(output[:, 1], output[:, 0] > card["extra"]["calibration"]["threshold"]):
            raise RuntimeError("ONNX threshold/flag mismatch")
        return {
            **transport_info,
            "order_id": reference["order_id"], "job_id": job_id, "status": info["status"],
            "device": card["training"]["device"],
            "execution_shape": info["summary"]["execution_shape"],
            "executor": stages[0]["execution_runtime"]["executor"],
            "delivery_type": capability["delivery_type"],
            "split_sizes": card["training"]["split_sizes"],
            "metrics": card["evaluation"]["summary"],
            "acceptance_status": info["acceptance_status"],
            "onnx_bytes": len(model.content),
            "scope": "synthetic smoke only; not engineering accuracy acceptance",
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, default=DEFAULT_REQUEST)
    parser.add_argument("--jobs-dir", type=Path)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--transport", choices=("in-process", "http"), default="in-process",
        help="http starts a dedicated loopback-only uvicorn server and uses real TCP",
    )
    args = parser.parse_args()
    if args.jobs_dir is None:
        with tempfile.TemporaryDirectory(prefix="dsnnml-minimal-anomaly-") as directory:
            result = verify(
                args.request.resolve(), Path(directory), args.timeout, args.device,
                transport=args.transport,
            )
    else:
        result = verify(
            args.request.resolve(), args.jobs_dir.resolve(), args.timeout, args.device,
            transport=args.transport,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
