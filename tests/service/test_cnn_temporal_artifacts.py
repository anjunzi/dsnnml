"""Tiny opaque files test hashing only, deliberately not model deserialization."""

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.checkpoint_integrity import checkpoint_identity
from dsnnml.service.cnn_temporal_artifacts import cnn_temporal_artifact_report
from tests.service.test_cnn_temporal_retention import graph


@pytest.fixture
def case(tmp_path):
    root = tmp_path / "run-owned"
    root.mkdir()
    def put(name, raw):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return {"sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.domain.cnn_temporal_graph import normalize_cnn_temporal_recipe
    from dsnnml.service.cnn_temporal_artifacts import _FILES
    from scripts.generate_cnn_temporal_sample import sample_parameters
    from tests.service.test_cnn_temporal_graph import recipe
    parameters = sample_parameters()
    canonical = normalize_cnn_temporal_recipe(recipe("source-run", "d" * 64, parameters))
    artifact = ArtifactRef.from_value({"artifact_id": "test-data", "uri": (root / "unread-data.npz").as_uri(),
        "kind": "dataset", "format": "npz", "version": "1", "checksum": "sha256:" + "e" * 64}).to_dict()
    dataset = hashlib.sha256(json.dumps({"contract": "cnn-grid-sequence-v1", "file_sha256": "e" * 64,
        "parameters": parameters}, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    card = {"model_identity": "a" * 64, "source_identity": "d" * 64, "dataset_identity": dataset,
            "input": {"parameters": parameters}}
    internal, public = {}, {}
    for name, target in _FILES.items():
        raw = json.dumps(card).encode() if name == "card.json" else b"opaque test bytes"
        internal[name] = put(".cnn-temporal-delivery-test/" + name, raw)
        public[target] = put(target, raw)
    public["cnn_temporal/base_card.json"] = put("cnn_temporal/base_card.json", b"{}")
    for name, value in (
        ("cnn_temporal_delivery.json", {"contract": "cnn-temporal-delivery-v1", "run_id": root.name,
          "model_identity": "a" * 64, "generation": ".cnn-temporal-delivery-test", "files": internal}),
        ("cnn_temporal_publication.json", {"contract": "cnn-temporal-publication-v1", "run_id": root.name,
          "model_identity": "a" * 64, "files": public}),
    ):
        put(name, json.dumps(value).encode())
    stem, identity = checkpoint_identity("LSTMBlackbox", "cnn_temporal_lstm", "b" * 64)
    filename = stem + "-" + "c" * 32 + ".pt"
    evidence = put("cnn_temporal_training/" + filename, b"opaque checkpoint")
    put("cnn_temporal_training/" + stem + "-resume.json", json.dumps({**identity, **evidence,
        "checkpoint_file": filename, "completed_epoch": 3}).encode())
    put("cnn_temporal_runtime.json", json.dumps({"contract": "cnn_temporal_v1", "run_id": root.name,
        "recipe_snapshot": canonical, "artifact": artifact, "resume_source_run_id": None}).encode())
    feature_evidence = put("cnn_temporal_features.npz", b"opaque feature bytes")
    feature = {"uri": (root / "cnn_temporal_features.npz").as_uri(), "kind": "stage_output", "format": "npz",
        "checksum": "sha256:" + feature_evidence["sha256"],
        "metadata": {"contract": "cnn-temporal-feature-stage-v1", "stage_identity": "f" * 64}}
    first = {"node_id": "cnn", "component": "CNNFieldEncoder", "status": "succeeded", "stage_id": "stage-1",
        "execution_runtime": {"run_id": root.name}, "inputs": {"training_data": artifact},
        "output_artifacts": {"features": feature}, "artifacts": {"features": str(root / "cnn_temporal_features.npz")},
        "artifact_integrity": {"features": {"path": str(root / "cnn_temporal_features.npz"), **feature_evidence}},
        "outputs": {"summary": {"source_identity": "d" * 64, "stage_identity": "f" * 64}}}
    second = {"node_id": "lstm", "component": "LSTMBlackbox", "status": "succeeded", "stage_id": "stage-2",
              "execution_runtime": {"run_id": root.name}, "inputs": {"features": feature}}
    put("stages/cnn.json", json.dumps(first).encode())
    put("stages/lstm.json", json.dumps(second).encode())
    source_root = root.parent / "source-run"
    source_info = {"job_id": "source-run", "status": "succeeded", "order_id": "source-order"}
    source_order = {"recipe_snapshot": graph("CNNFieldEncoder")}
    def source_put(name, raw):
        path = source_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return {"path": str(path), "size_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    source_put("order.json", json.dumps(source_order).encode())
    source_put("status.json", json.dumps(source_info).encode())
    native = source_put("cnn/cnn_field.pt", b"opaque source weights")
    model = source_put("onnx/blackbox_step.onnx", b"opaque source ONNX")
    source_put("stages/cnn.json", json.dumps({"component": "CNNFieldEncoder", "node_id": "cnn",
        "status": "succeeded", "execution_fingerprint": "1" * 64, "execution_runtime": {"run_id": "source-run"},
        "artifacts": {"checkpoint": native["path"], "model": model["path"]},
        "artifact_integrity": {"checkpoint": native, "model": model}}).encode())
    return {"info": {"job_id": root.name, "status": "succeeded"},
            "order": {"recipe_snapshot": canonical, "data_bindings": {"cnn.training_data": artifact}}, "root": root,
            "source_lookup": lambda source_id: (source_info, source_order) if source_id == "source-run" else (None, None)}


def test_file_only_check_is_read_only_and_not_cleanup_permission(case):
    before = {str(p): p.read_bytes() for p in case["root"].parent.rglob("*") if p.is_file()}
    result = cnn_temporal_artifact_report(**case)
    assert result["status"] == "files_verified", result
    assert len(result["files"]) == 14
    assert len(result["source_files"]) == 5
    assert not result["cleanup_allowed"] and not result["references_checked"]
    assert "model_and_optimizer_payload" in result["pending_checks"]
    assert before == {str(p): p.read_bytes() for p in case["root"].parent.rglob("*") if p.is_file()}


def test_retry_runtime_matches_authoritative_lineage(case):
    case["info"]["source_job_id"] = "failed-run"
    path = case["root"] / "cnn_temporal_runtime.json"
    runtime = json.loads(path.read_text())
    runtime["resume_source_run_id"] = "failed-run"
    path.write_text(json.dumps(runtime))
    assert cnn_temporal_artifact_report(**case)["status"] == "files_verified"
    case["info"]["source_job_id"] = "different-run"
    assert cnn_temporal_artifact_report(**case)["status"] == "invalid"


@pytest.mark.parametrize("fault", ["missing", "digest", "internal_digest", "unknown_path", "generation_escape", "identity",
                                 "bad_json", "bad_size", "checkpoint_digest", "checkpoint_missing"])
def test_corrupt_files_fail_closed(case, fault):
    root = case["root"]
    path = root / "cnn_temporal_publication.json"
    receipt = json.loads(path.read_text())
    if fault == "missing":
        (root / "onnx/blackbox_step.onnx").unlink()
    elif fault in {"digest", "internal_digest"}:
        target = "onnx/blackbox_step.onnx" if fault == "digest" else ".cnn-temporal-delivery-test/model.onnx"
        path_to_damage = root / target
        path_to_damage.write_bytes(b"x" * path_to_damage.stat().st_size)
    elif fault == "checkpoint_missing":
        next((root / "cnn_temporal_training").glob("*.pt")).unlink()
    elif fault == "checkpoint_digest":
        next((root / "cnn_temporal_training").glob("*.pt")).write_bytes(b"broken checkpoint")
    elif fault == "generation_escape":
        path = root / "cnn_temporal_delivery.json"
        receipt = json.loads(path.read_text())
        receipt["generation"] = "../outside"
        path.write_text(json.dumps(receipt))
    elif fault == "bad_json":
        path.write_bytes(b"not JSON")
    else:
        if fault == "unknown_path":
            receipt["files"]["../outside"] = receipt["files"].pop("onnx/blackbox_step.onnx")
        elif fault == "identity":
            receipt["run_id"] = "other-run"
        else:
            receipt["files"]["onnx/blackbox_step.onnx"]["size_bytes"] = True
        path.write_text(json.dumps(receipt))
    assert cnn_temporal_artifact_report(**case)["status"] == "invalid"


@pytest.mark.parametrize("status", ["pending", "running", "canceling", "failed", "canceled"])
def test_non_success_does_not_read_missing_workspace(case, status):
    case["info"]["status"] = status
    case["root"] = case["root"] / "absent"
    assert cnn_temporal_artifact_report(**case)["status"] == "not_checked"


def test_budget_and_busy_are_not_integrity_success(case, monkeypatch):
    import dsnnml.service.cnn_temporal_artifacts as module
    with module._SLOT:
        assert cnn_temporal_artifact_report(**case)["issues"][0]["code"] == "ARTIFACT_INSPECTION_BUSY"
    monkeypatch.setattr(module, "MAX_BYTES", 1)
    assert cnn_temporal_artifact_report(**case)["status"] == "incomplete"
    monkeypatch.setattr(module, "MAX_BYTES", 768 * 1024 * 1024)
    monkeypatch.setattr(module, "MAX_SECONDS", 0)
    assert cnn_temporal_artifact_report(**case)["status"] == "incomplete"


def test_redirected_file_rejected_before_read(case, monkeypatch):
    from pathlib import Path
    original = Path.resolve
    target = case["root"] / "onnx/blackbox_step.onnx"
    def resolve(path, *args, **kwargs):
        if path == target:
            return case["root"].parent / "outside"
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "resolve", resolve)
    assert cnn_temporal_artifact_report(**case)["status"] == "invalid"


def test_oversized_receipt_and_unsupported_recipe(case):
    path = case["root"] / "cnn_temporal_publication.json"
    path.write_bytes(b" " * (64 * 1024 + 1))
    assert cnn_temporal_artifact_report(**case)["status"] == "invalid"
    case["order"] = {"recipe_snapshot": graph("CNNFieldEncoder")}
    assert cnn_temporal_artifact_report(**case)["status"] == "not_checked"


def test_http_unknown_run_is_404_and_known_run_is_read_only(case, monkeypatch):
    with TestClient(create_app(jobs_dir=case["root"].parent)) as client:
        manager = client.app.state.manager
        assert client.post("/jobs/absent/cnn-temporal-artifacts/validate").status_code == 404
        manager._jobs[case["root"].name] = case["info"]
        source_info, source_order = case["source_lookup"]("source-run")
        manager._jobs["source-run"] = source_info
        monkeypatch.setattr(manager._orders, "get", lambda key: {"order": source_order if key == "source-order" else case["order"]})
        response = client.post(f"/jobs/{case['root'].name}/cnn-temporal-artifacts/validate")
        assert response.status_code == 200 and response.json()["status"] == "files_verified", response.text
        assert manager.get(case["root"].name) == case["info"]


@pytest.mark.parametrize("fault", ["runtime_recipe", "runtime_artifact", "resume_source", "missing_runtime",
    "feature_bytes", "stage_source", "stage_runtime", "stage_status", "stage_identity", "consumer_binding",
    "duplicate_stage", "missing_stage", "stage_null_runtime", "too_many_entries"])
def test_runtime_and_feature_links_fail_closed(case, fault):
    root = case["root"]
    path = root / "cnn_temporal_runtime.json"
    if fault == "missing_runtime":
        path.unlink()
    elif fault in {"runtime_recipe", "runtime_artifact", "resume_source"}:
        value = json.loads(path.read_text())
        if fault == "runtime_recipe":
            value["recipe_snapshot"]["nodes"][1]["parameters"]["lr"] = .2
        elif fault == "runtime_artifact":
            value["artifact"]["version"] = "changed"
        else:
            value["resume_source_run_id"] = "unrecorded-parent"
        path.write_text(json.dumps(value))
    elif fault == "feature_bytes":
        path = root / "cnn_temporal_features.npz"
        path.write_bytes(b"x" * path.stat().st_size)
    elif fault == "too_many_entries":
        for number in range(65):
            (root / "stages" / str(number)).touch()
    else:
        path = root / "stages" / ("lstm.json" if fault == "consumer_binding" else "cnn.json")
        value = json.loads(path.read_text())
        if fault == "missing_stage":
            path.unlink()
        elif fault == "duplicate_stage":
            (path.parent / "duplicate.json").write_text(json.dumps(value))
        else:
            if fault == "stage_source":
                value["outputs"]["summary"]["source_identity"] = "0" * 64
            elif fault == "stage_runtime":
                value["execution_runtime"]["run_id"] = "different-run"
            elif fault == "stage_status":
                value["status"] = "failed"
            elif fault == "stage_identity":
                value["stage_id"] = "stage-9"
            elif fault == "stage_null_runtime":
                value["execution_runtime"] = None
            else:
                value["inputs"]["features"]["checksum"] = "sha256:" + "0" * 64
            path.write_text(json.dumps(value))
    assert cnn_temporal_artifact_report(**case)["status"] == "invalid"


@pytest.mark.parametrize("fault", ["missing_record", "failed_record", "order_drift", "status_drift", "missing_native",
    "native_digest", "onnx_digest", "stage_failed", "stage_run", "stage_path", "duplicate_stage", "hpo"])
def test_source_dependency_files_fail_closed(case, fault):
    root = case["root"].parent / "source-run"
    info, order = case["source_lookup"]("source-run")
    if fault == "missing_record":
        case["source_lookup"] = lambda source_id: (None, None)
    elif fault == "failed_record":
        info["status"] = "failed"
    elif fault == "hpo":
        order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"] = {}
        (root / "order.json").write_text(json.dumps(order))
    elif fault in {"order_drift", "status_drift"}:
        (root / ("order.json" if fault == "order_drift" else "status.json")).write_text("{}")
    elif fault == "missing_native":
        (root / "cnn/cnn_field.pt").unlink()
    elif fault in {"native_digest", "onnx_digest"}:
        path = root / ("cnn/cnn_field.pt" if fault == "native_digest" else "onnx/blackbox_step.onnx")
        path.write_bytes(b"x" * path.stat().st_size)
    else:
        path = root / "stages/cnn.json"
        stage = json.loads(path.read_text())
        if fault == "duplicate_stage":
            path = root / "stages/duplicate.json"
        elif fault == "stage_failed":
            stage["status"] = "failed"
        elif fault == "stage_run":
            stage["execution_runtime"]["run_id"] = "other"
        else:
            stage["artifacts"]["checkpoint"] = str(root.parent / "external.pt")
        path.write_text(json.dumps(stage))
    assert cnn_temporal_artifact_report(**case)["status"] == "invalid"


@pytest.mark.parametrize("field", ["source_identity", "dataset_identity", "model_identity", "input"])
def test_card_association_rejected_even_when_file_hashes_updated(case, field):
    root = case["root"]
    path = root / "cnn_temporal/delivery_card.json"
    card = json.loads(path.read_text())
    card[field] = {"parameters": {}} if field == "input" else "0" * 64
    raw = json.dumps(card).encode()
    evidence = {"sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}
    path.write_bytes(raw)
    (root / ".cnn-temporal-delivery-test/card.json").write_bytes(raw)
    for filename, key in (("cnn_temporal_publication.json", "cnn_temporal/delivery_card.json"),
                          ("cnn_temporal_delivery.json", "card.json")):
        path = root / filename
        manifest = json.loads(path.read_text())
        manifest["files"][key] = evidence
        path.write_text(json.dumps(manifest))
    assert cnn_temporal_artifact_report(**case)["status"] == "invalid"
