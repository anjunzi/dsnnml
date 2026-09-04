"""Verify both minimal production orders through an already running HTTP service."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

TERMINAL_STATUSES = frozenset({"succeeded", "failed", "canceled"})


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def load_request(request_path: Path, data_root: Path) -> dict[str, Any]:
    """Load a sample order and remap its artifacts to the container data root."""
    payload = json.loads(request_path.read_text(encoding="utf-8"))
    bindings = payload.get("data_bindings")
    if not isinstance(bindings, dict) or not bindings:
        raise ValueError(f"sample request has no data bindings: {request_path}")
    source_dir = request_path.parent
    expected_files = {path.name: path for path in source_dir.iterdir() if path.is_file()}
    for binding in bindings.values():
        if not isinstance(binding, dict):
            raise ValueError("sample data binding must be an object")
        raw_uri = binding.get("uri")
        if not isinstance(raw_uri, str):
            raise ValueError("sample data binding URI must be a string")
        filename = Path(urllib.parse.urlparse(raw_uri).path).name
        source = expected_files.get(filename)
        if source is None:
            raise FileNotFoundError(f"sample artifact is missing: {filename}")
        expected_checksum = binding.get("checksum")
        if expected_checksum != file_sha256(source):
            raise ValueError(f"sample artifact checksum mismatch: {filename}")
        target = data_root / source_dir.name / filename
        binding["uri"] = target.as_posix()
    # Every invocation must create a new immutable smoke order on the target.
    payload["idempotency_key"] = (
        f"deployment-smoke-{source_dir.name}-{time.time_ns()}"
    )
    return payload


class ServiceClient:
    def __init__(self, base_url: str, timeout: float = 10.0):
        parsed = urllib.parse.urlsplit(base_url)
        if (
            parsed.scheme != "http"
            or not parsed.hostname
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("base URL must be an internal plain HTTP origin")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("base URL must not contain credentials")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def request(self, method: str, path: str, payload: Any = None) -> Any:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            method=method,
            headers={"Content-Type": "application/json"} if body is not None else {},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                content = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:4096]
            raise RuntimeError(f"HTTP {exc.code} for {method} {path}: {detail}") from exc
        return json.loads(content.decode("utf-8"))

    def bytes(self, path: str) -> bytes:
        try:
            with urllib.request.urlopen(f"{self.base_url}{path}", timeout=self.timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"HTTP {exc.code} for GET {path}") from exc


def wait_terminal(
    client: ServiceClient, job_id: str, timeout: float, poll_interval: float
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = client.request("GET", f"/jobs/{job_id}")
        if status.get("status") in TERMINAL_STATUSES:
            return status
        time.sleep(poll_interval)
    raise TimeoutError(f"job {job_id} did not reach a terminal state in {timeout} seconds")


def verify_order(
    client: ServiceClient,
    *,
    request_path: Path,
    data_root: Path,
    expected_components: Sequence[str],
    timeout: float,
    poll_interval: float,
) -> dict[str, Any]:
    payload = load_request(request_path, data_root)
    graph = client.request(
        "POST", "/model-graphs/validate", {"graph": payload["recipe_snapshot"]}
    )
    if graph.get("valid") is not True or graph.get("production_ready") is not True:
        raise RuntimeError(f"sample graph is not production ready: {graph}")
    reference = client.request("POST", "/production-orders", payload)
    order_id, job_id = reference.get("order_id"), reference.get("job_id")
    if not isinstance(order_id, str) or not isinstance(job_id, str):
        raise RuntimeError(f"production order returned invalid identity: {reference}")
    status = wait_terminal(client, job_id, timeout, poll_interval)
    if status.get("status") != "succeeded":
        raise RuntimeError(f"production job failed: {status.get('error')}")

    stages = client.request("GET", f"/jobs/{job_id}/stages")
    if not isinstance(stages, list):
        raise RuntimeError("stage response must be an array")
    components = [item.get("component") for item in stages]
    if components != list(expected_components):
        raise RuntimeError(f"unexpected production stages: {components}")
    if any(item.get("status") != "succeeded" for item in stages):
        raise RuntimeError("one or more production stages did not succeed")
    if any(
        not isinstance(item.get("execution_runtime"), Mapping)
        or item["execution_runtime"].get("executor") != "node_process"
        for item in stages
    ):
        raise RuntimeError("one or more production stages did not use node_process")

    card = client.request("GET", f"/jobs/{job_id}/card")
    if not isinstance(card, dict) or "model_contract" not in card:
        raise RuntimeError("model card is missing its delivery contract")
    model = client.bytes(f"/jobs/{job_id}/model")
    if len(model) < 8 or model[:4] == b"<htm":
        raise RuntimeError("model endpoint did not return an ONNX binary")
    return {
        "order_id": order_id,
        "job_id": job_id,
        "status": status["status"],
        "acceptance_status": status.get("acceptance_status"),
        "components": components,
        "executors": [item["execution_runtime"]["executor"] for item in stages],
        "onnx_bytes": len(model),
    }


def verify_deployed_service(
    *,
    base_url: str,
    source_root: Path,
    data_root: Path,
    timeout: float,
    poll_interval: float,
) -> dict[str, Any]:
    client = ServiceClient(base_url)
    health = client.request("GET", "/health")
    if health.get("status") != "ok":
        raise RuntimeError(f"service health check failed: {health}")
    openapi = client.request("GET", "/openapi.json")
    paths = openapi.get("paths")
    if not isinstance(paths, dict) or len(paths) != 19:
        raise RuntimeError("public OpenAPI path count does not match the reviewed baseline")

    sample_root = source_root / "sample_data"
    field = verify_order(
        client,
        request_path=sample_root / "minimal_field_chain" / "production_order.local.json",
        data_root=data_root,
        expected_components=("PODReducer", "GNNTopologyModel", "PODDecoder"),
        timeout=timeout,
        poll_interval=poll_interval,
    )
    lstm = verify_order(
        client,
        request_path=sample_root
        / "minimal_lstm_blackbox"
        / "production_order.local.json",
        data_root=data_root,
        expected_components=("LSTMBlackbox",),
        timeout=timeout,
        poll_interval=poll_interval,
    )
    return {"health": health, "openapi_path_count": len(paths), "field": field, "lstm": lstm}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://dsnnml-api:8080")
    parser.add_argument("--source-root", type=Path, default=Path("/opt/dsnnml"))
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/opt/dsnnml/sample_data"),
        help="Path to the same sample_data directory inside the API container.",
    )
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--poll-interval", type=float, default=1.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.timeout <= 0 or not 0.1 <= args.poll_interval <= 30:
        raise ValueError("timeout must be positive and poll interval must be in [0.1, 30]")
    result = verify_deployed_service(
        base_url=args.base_url,
        source_root=args.source_root.resolve(),
        data_root=args.data_root,
        timeout=args.timeout,
        poll_interval=args.poll_interval,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
