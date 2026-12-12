from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import verify_deployed_service as smoke
from scripts.verify_deployed_service import ServiceClient, load_request, validate_public_operations

ROOT = Path(__file__).resolve().parents[2]


def test_sample_orders_are_remapped_without_changing_source_files():
    request_path = (
        ROOT
        / "sample_data"
        / "minimal_field_chain"
        / "production_order.local.json"
    )
    original = request_path.read_bytes()

    payload = load_request(request_path, Path("/opt/dsnnml/sample_data"))

    uris = {binding["uri"] for binding in payload["data_bindings"].values()}
    assert uris == {
        "/opt/dsnnml/sample_data/minimal_field_chain/field_training_minimal.npz"
    }
    assert payload["idempotency_key"].startswith("deployment-smoke-minimal_field_chain-")
    assert request_path.read_bytes() == original


def test_all_checked_in_sample_artifact_hashes_match():
    request_paths = sorted(
        (ROOT / "sample_data").glob("minimal_*/production_order*.json")
    )
    # Shipped templates only; the two generated POD requests are not repository files.
    expected = {
        "minimal_cnn_1d/production_order.json",
        "minimal_cnn_3d/production_order.json",
        "minimal_cnn_field/production_order.local.json",
        "minimal_field_chain/production_order.local.json",
        "minimal_field_surrogate/production_order.local.json",
        "minimal_image_classifier/production_order.json",
        "minimal_joint_temporal/production_order.local.json",
        "minimal_lstm_blackbox/production_order.local.json",
        "minimal_modal_compensation/production_order.local.json",
        "minimal_rbf_reconstruction/production_order.local.json",
        "minimal_reduction_rom/production_order.balanced_truncation.local.json",
        "minimal_reduction_rom/production_order.dmd.local.json",
        "minimal_reduction_rom/production_order.krylov.local.json",
        "minimal_reduction_rom/production_order.pod.local.json",
        "minimal_sac_simulation/production_order.local.json",
        "minimal_same_grid_temporal/production_order.local.json",
        "minimal_transformer_anomaly/production_order.local.json",
    }
    assert {path.relative_to(ROOT / "sample_data").as_posix() for path in request_paths} == expected
    for request_path in request_paths:
        original = request_path.read_bytes()
        payload = load_request(request_path, Path("/opt/dsnnml/sample_data"))
        assert payload["data_bindings"]
        assert request_path.read_bytes() == original


@pytest.mark.parametrize(
    "url",
    [
        "https://api:8080",
        "http://user:secret@api:8080",
        "http://api:8080?token=secret",
        "http://api:8080/api",
        "file:///tmp/socket",
    ],
)
def test_service_client_rejects_non_internal_plain_http_origins(url: str):
    with pytest.raises(ValueError):
        ServiceClient(url)


def test_sample_requests_remain_valid_json():
    for request_path in (ROOT / "sample_data").glob(
        "minimal_*/production_order*.json"
    ):
        assert isinstance(json.loads(request_path.read_text(encoding="utf-8")), dict)


def test_reviewed_operations_match_current_service_without_jobs(tmp_path):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app

    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        schema = client.get("/openapi.json").json()
        count = validate_public_operations(schema, ROOT / "deployment/docker/public-api-operations.json")
        assert count == len(schema["paths"])
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("change", ["rename", "method", "extra", "missing", "malformed"])
def test_wrong_operations_rejected_even_when_path_count_matches(tmp_path, change):
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"schema_version": 1, "operations": {"/health": ["get"]}}), encoding="utf-8")
    paths = {"/health": {"get": {}}}
    if change == "rename":
        paths = {"/wrong": {"get": {}}}
    elif change == "method":
        paths = {"/health": {"post": {}}}
    elif change == "extra":
        paths["/unexpected"] = {"get": {}}
    elif change == "missing":
        paths = {}
    else:
        paths = {"/health": []}
    with pytest.raises(RuntimeError, match="OpenAPI"):
        validate_public_operations({"paths": paths}, path)


@pytest.mark.parametrize("timeout,interval", [
    (float("nan"), 1), (float("inf"), 1), (0, 1), (-1, 1), (True, 1),
    ("10", 1), (10, float("nan")), (10, float("inf")), (10, True), (10, 0), (10, 31),
])
def test_invalid_wait_limits_reject_before_submission(monkeypatch, timeout, interval):
    monkeypatch.setattr(smoke, "load_request", lambda *a: pytest.fail("read request"))
    monkeypatch.setattr(smoke, "ServiceClient", lambda *a: pytest.fail("create client"))
    with pytest.raises(ValueError):
        smoke.verify_order(None, request_path=ROOT, data_root=ROOT, expected_components=[],
                           timeout=timeout, poll_interval=interval)
    with pytest.raises(ValueError):
        smoke.verify_deployed_service(base_url="http://api", source_root=ROOT, data_root=ROOT,
                                      timeout=timeout, poll_interval=interval)


@pytest.mark.parametrize("cancel_fails", [False, True])
def test_timeout_requests_cancel_for_only_new_owned_job(monkeypatch, cancel_fails):
    calls = []
    original = TimeoutError("poll deadline")
    monkeypatch.setattr(smoke, "load_request", lambda *a: {"recipe_snapshot": {}})
    def timeout(*args):
        raise original
    monkeypatch.setattr(smoke, "wait_terminal", timeout)
    class Client:
        def request(self, method, path, payload=None):
            calls.append((method, path))
            if path == "/model-graphs/validate":
                return {"valid": True, "production_ready": True}
            if path == "/production-orders":
                return {"order_id": "new-order", "job_id": "new-job"}
            assert path == "/jobs/new-job/cancel"
            if cancel_fails:
                raise RuntimeError("private cancellation diagnostic")
            return {"status": "cancel_requested"}
    with pytest.raises(TimeoutError) as error:
        smoke.verify_order(Client(), request_path=ROOT, data_root=ROOT, expected_components=[],
                           timeout=1, poll_interval=0.1)
    assert error.value.__cause__ is original
    assert calls[-1] == ("POST", "/jobs/new-job/cancel")
    assert len(calls) == 3
    assert "private" not in str(error.value)
    assert ("may still be active" if cancel_fails else "terminal state not verified") in str(error.value)


@pytest.mark.parametrize("status", ["succeeded", "failed", "canceled"])
def test_wait_terminal_is_read_only_for_already_terminal_job(status):
    class Client:
        def request(self, method, path):
            assert (method, path) == ("GET", "/jobs/owned")
            return {"status": status}
    assert smoke.wait_terminal(Client(), "owned", 1, 0.1) == {"status": status}


def test_poll_sleep_is_capped_to_remaining_deadline(monkeypatch):
    times = iter([0, 0, 0.95, 1])
    sleeps = []
    monkeypatch.setattr(smoke.time, "monotonic", lambda: next(times))
    monkeypatch.setattr(smoke.time, "sleep", sleeps.append)
    class Client:
        def request(self, method, path):
            assert method == "GET"
            return {"status": "running"}
    with pytest.raises(TimeoutError):
        smoke.wait_terminal(Client(), "owned", 1, 30)
    assert sleeps == [pytest.approx(0.05)]


def _minimal_onnx():
    import onnx
    helper = onnx.helper
    graph = helper.make_graph(
        [helper.make_node("Identity", ["x"], ["y"])], "smoke",
        [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


def test_download_checker_accepts_real_model_and_reports_exact_digest():
    import hashlib
    content = _minimal_onnx().SerializeToString()
    assert smoke.validate_onnx_download(content) == "sha256:" + hashlib.sha256(content).hexdigest()


@pytest.mark.parametrize("valid", [True, False])
def test_order_verification_checks_download_before_success(monkeypatch, valid):
    monkeypatch.setattr(smoke, "load_request", lambda *a: {"recipe_snapshot": {"graph_id": "sample"}})
    content = _minimal_onnx().SerializeToString() if valid else b"not really an onnx artifact"
    class Client:
        def request(self, method, path, payload=None):
            return {
                "/model-graphs/validate": {"valid": True, "production_ready": True},
                "/production-orders": {"order_id": "order", "job_id": "job"},
                "/jobs/job": {"status": "succeeded", "acceptance_status": "not_requested"},
                "/jobs/job/stages": [{"component": "LSTMBlackbox", "status": "succeeded",
                                      "execution_runtime": {"executor": "node_process"}}],
                "/jobs/job/card": _smoke_card(),
            }[path]
        def bytes(self, path):
            assert path == "/jobs/job/model"
            return content
    def verify():
        return smoke.verify_order(Client(), request_path=ROOT, data_root=ROOT,
                                  expected_components=["LSTMBlackbox"], timeout=1, poll_interval=0.1)
    if valid:
        result = verify()
        assert result["onnx_structure_valid"] is True
        assert result["onnx_checksum"] == smoke.validate_onnx_download(content)
    else:
        with pytest.raises(RuntimeError, match="valid self-contained ONNX"):
            verify()


@pytest.mark.parametrize("kind", ["text", "html", "empty_proto", "invalid_graph", "external", "nested_external"])
def test_download_checker_rejects_non_models_and_external_data(kind):
    import onnx
    model = _minimal_onnx()
    if kind == "text":
        content = b"this is not an ONNX model"
    elif kind == "html":
        content = b"<!DOCTYPE html><html>gateway error</html>"
    elif kind == "empty_proto":
        content = onnx.ModelProto().SerializeToString()
    else:
        if kind == "invalid_graph":
            model.graph.node[0].input[0] = "missing"
        else:
            tensor = onnx.TensorProto(name="weights", data_type=onnx.TensorProto.FLOAT, dims=[1])
            tensor.data_location = onnx.TensorProto.EXTERNAL
            tensor.external_data.add(key="location", value="must-not-read.bin")
            if kind == "external":
                model.graph.initializer.append(tensor)
            else:
                # Validating only root initializers would miss tensor attributes.
                model.graph.node.append(onnx.helper.make_node("Constant", [], ["unused"], value=tensor))
        content = model.SerializeToString()
    with pytest.raises(RuntimeError, match="valid self-contained ONNX") as error:
        smoke.validate_onnx_download(content)
    if kind in {"external", "nested_external"}:
        assert isinstance(error.value.__cause__, ValueError)
        assert "external tensor data" in str(error.value.__cause__)


@pytest.mark.parametrize("criteria", [[], [{"criterion_id": "required"}]])
@pytest.mark.parametrize("acceptance", ["passed", "not_requested", "failed", "error", None, "unknown"])
def test_successful_job_requires_expected_acceptance_before_artifacts(monkeypatch, criteria, acceptance):
    monkeypatch.setattr(smoke, "load_request", lambda *a: {
        "recipe_snapshot": {}, "acceptance_criteria": criteria,
    })
    calls = []
    class ReachedArtifacts(Exception):
        pass
    class Client:
        def request(self, method, path, payload=None):
            calls.append(path)
            if path == "/model-graphs/validate":
                return {"valid": True, "production_ready": True}
            if path == "/production-orders":
                return {"order_id": "order", "job_id": "job"}
            if path == "/jobs/job":
                return {"status": "succeeded", "acceptance_status": acceptance}
            assert path == "/jobs/job/stages"
            raise ReachedArtifacts
    expected = "passed" if criteria else "not_requested"
    if acceptance == expected:
        with pytest.raises(ReachedArtifacts):
            smoke.verify_order(Client(), request_path=ROOT, data_root=ROOT,
                               expected_components=[], timeout=1, poll_interval=0.1)
    else:
        with pytest.raises(RuntimeError, match="succeeded but acceptance"):
            smoke.verify_order(Client(), request_path=ROOT, data_root=ROOT,
                               expected_components=[], timeout=1, poll_interval=0.1)
        assert calls == ["/model-graphs/validate", "/production-orders", "/jobs/job"]


def _smoke_card():
    return {"job_id": "job", "model_contract": {
        "contract_version": "1.0", "output_asset_count": 1,
        "model_graph": {"graph_id": "sample"},
        "delivery_capability": {"requested_format": "onnx", "primary_format": "onnx",
                                "primary_artifact_ready": True,
                                "available_formats": ["onnx"], "downloadable_formats": ["onnx"]},
    }}


@pytest.mark.parametrize("change", ["job", "graph", "version", "count", "ready", "requested",
                                    "primary", "available", "downloadable", "missing", "null"])
def test_model_card_rejects_identity_and_delivery_mismatch(change):
    card = _smoke_card()
    contract = card["model_contract"]
    if change == "job":
        card["job_id"] = "another-job"
    elif change == "graph":
        contract["model_graph"]["graph_id"] = "another-graph"
    elif change == "version":
        contract["contract_version"] = "unknown"
    elif change == "count":
        contract["output_asset_count"] = True
    elif change == "missing":
        card.pop("model_contract")
    elif change == "null":
        card = None
    else:
        key, value = {
            "ready": ("primary_artifact_ready", False), "requested": ("requested_format", "bundle"),
            "primary": ("primary_format", "bundle"), "available": ("available_formats", []),
            "downloadable": ("downloadable_formats", "onnx"),
        }[change]
        contract["delivery_capability"][key] = value
    with pytest.raises(RuntimeError, match="model card"):
        smoke.validate_model_card(card, "job", "sample")


def test_model_card_accepts_current_contract_with_extra_fields():
    card = _smoke_card()
    card["extra"] = {"future": True}
    smoke.validate_model_card(card, "job", "sample")
