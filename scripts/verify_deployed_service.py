"""Verify both minimal production orders through an already running HTTP service."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import typing as _typing
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

TERMINAL_STATUSES = frozenset({"succeeded", "failed", "canceled"})
HTTP_METHODS = frozenset({"get", "put", "post", "delete", "options", "head", "patch", "trace"})


def validate_wait_limits(timeout: float, poll_interval: float) -> None:
    if (type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0
            or type(poll_interval) not in (int, float) or not math.isfinite(poll_interval)
            or not 0.1 <= poll_interval <= 30):
        raise ValueError("timeout must be finite and positive; poll interval must be in [0.1, 30]")


def validate_public_operations(openapi: Mapping[str, Any], baseline_path: Path) -> int:
    """Require exact reviewed paths/methods, not an obsolete or spoofable count."""
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    expected = baseline.get("operations")
    if (baseline.get("schema_version") != 1 or not isinstance(expected, dict) or not expected
            or any(not isinstance(path, str) or not path.startswith("/")
                   or not isinstance(methods, list) or not methods
                   or any(not isinstance(method, str) or method not in HTTP_METHODS for method in methods)
                   or methods != sorted(set(methods)) for path, methods in expected.items())):
        raise ValueError("invalid public API operation baseline")
    paths = openapi.get("paths")
    if not isinstance(paths, dict) or any(not isinstance(value, dict) for value in paths.values()):
        raise RuntimeError("public OpenAPI paths must be an object of path items")
    actual = {path: sorted(method for method in value if method in HTTP_METHODS)
              for path, value in paths.items()}
    if actual != expected:
        raise RuntimeError("public OpenAPI paths/methods do not match the reviewed baseline")
    return len(paths)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def validate_onnx_download(content: bytes) -> str:
    """Check a self-contained model without loading weights from local paths."""
    import onnx

    try:
        model = onnx.load_model_from_string(content)
        # Walk protobuf messages, including nested graphs, sparse tensors and
        # functions. Never follow external-data locations supplied by a server.
        pending = [model]
        while pending:
            message = pending.pop()
            if isinstance(message, onnx.TensorProto):
                if message.external_data or message.data_location == onnx.TensorProto.EXTERNAL:
                    raise ValueError("single-file download contains external tensor data")
            for field, value in message.ListFields():
                if field.type == field.TYPE_MESSAGE:
                    pending.extend(value if field.label == field.LABEL_REPEATED else [value])
        onnx.checker.check_model(model)
    except Exception as exc:
        raise RuntimeError("model endpoint did not return a valid self-contained ONNX model") from exc
    return "sha256:" + hashlib.sha256(content).hexdigest()


def validate_model_card(card: Any, job_id: str, graph_id: str) -> None:
    """Check the smoke order's existing delivery contract, not tensor semantics."""
    if not isinstance(card, dict) or card.get("job_id") != job_id:
        raise RuntimeError("model card does not belong to the submitted job")
    contract = card.get("model_contract")
    if (not isinstance(contract, dict) or contract.get("contract_version") != "1.0"
            or type(contract.get("output_asset_count")) is not int
            or contract["output_asset_count"] != 1):
        raise RuntimeError("model card has an invalid single-asset delivery contract")
    graph = contract.get("model_graph")
    if (not isinstance(graph_id, str) or not graph_id or not isinstance(graph, dict)
            or graph.get("graph_id") != graph_id):
        raise RuntimeError("model card graph does not match the submitted sample")
    delivery = contract.get("delivery_capability")
    if (not isinstance(delivery, dict) or delivery.get("requested_format") != "onnx"
            or delivery.get("primary_format") != "onnx"
            or delivery.get("primary_artifact_ready") is not True
            or not isinstance(delivery.get("available_formats"), list)
            or "onnx" not in delivery["available_formats"]
            or not isinstance(delivery.get("downloadable_formats"), list)
            or "onnx" not in delivery["downloadable_formats"]):
        raise RuntimeError("model card does not confirm a ready downloadable ONNX artifact")


def load_request(request_path: Path, data_root: Path) -> _typing.Dict[str, Any]:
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
        validate_wait_limits(timeout, 1.0)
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
) -> _typing.Dict[str, Any]:
    validate_wait_limits(timeout, poll_interval)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = client.request("GET", f"/jobs/{job_id}")
        if status.get("status") in TERMINAL_STATUSES:
            return status
        time.sleep(min(poll_interval, max(0, deadline - time.monotonic())))
    raise TimeoutError(f"job {job_id} did not reach a terminal state in {timeout} seconds")


def verify_order(
    client: ServiceClient,
    *,
    request_path: Path,
    data_root: Path,
    expected_components: Sequence[str],
    timeout: float,
    poll_interval: float,
) -> _typing.Dict[str, Any]:
    validate_wait_limits(timeout, poll_interval)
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
    try:
        status = wait_terminal(client, job_id, timeout, poll_interval)
    except TimeoutError as exc:
        # Only the freshly submitted job is owned here. Cancellation is a request,
        # not proof of terminal state or worker/resource cleanup.
        try:
            client.request("POST", f"/jobs/{job_id}/cancel",
                           {"reason": "deployment smoke verifier timed out"})
        except Exception as cancel_error:
            raise TimeoutError(
                f"job {job_id} wait timed out; cancellation request failed "
                f"({type(cancel_error).__name__}); task may still be active"
            ) from exc
        raise TimeoutError(
            f"job {job_id} wait timed out; cancellation requested; terminal state not verified"
        ) from exc
    if status.get("status") != "succeeded":
        raise RuntimeError(f"production job failed: {status.get('error')}")
    expected_acceptance = "passed" if payload.get("acceptance_criteria") else "not_requested"
    if status.get("acceptance_status") != expected_acceptance:
        raise RuntimeError(
            f"production job succeeded but acceptance status is {status.get('acceptance_status')!r}; "
            f"expected {expected_acceptance!r} for the submitted sample"
        )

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
    validate_model_card(card, job_id, payload["recipe_snapshot"].get("graph_id"))
    model = client.bytes(f"/jobs/{job_id}/model")
    model_checksum = validate_onnx_download(model)
    return {
        "order_id": order_id,
        "job_id": job_id,
        "status": status["status"],
        "acceptance_status": status.get("acceptance_status"),
        "components": components,
        "executors": [item["execution_runtime"]["executor"] for item in stages],
        "onnx_bytes": len(model),
        "onnx_checksum": model_checksum,
        "onnx_structure_valid": True,
    }


def verify_deployed_service(
    *,
    base_url: str,
    source_root: Path,
    data_root: Path,
    timeout: float,
    poll_interval: float,
) -> _typing.Dict[str, Any]:
    validate_wait_limits(timeout, poll_interval)
    client = ServiceClient(base_url)
    health = client.request("GET", "/health")
    if health.get("status") != "ok":
        raise RuntimeError(f"service health check failed: {health}")
    openapi = client.request("GET", "/openapi.json")
    path_count = validate_public_operations(
        openapi, source_root / "deployment/docker/public-api-operations.json"
    )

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
    return {"health": health, "openapi_path_count": path_count, "field": field, "lstm": lstm}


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


def main(argv: _typing.Union[Sequence[str], None] = None) -> int:
    args = build_parser().parse_args(argv)
    validate_wait_limits(args.timeout, args.poll_interval)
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
