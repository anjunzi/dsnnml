"""Owned source evidence: tiny real CNN jobs, read-only previews, no GPU."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.cnn_temporal_source import load_cnn_temporal_source
from dsnnml.service.cnn_temporal_source_validation import _validate, cnn_temporal_source_report
from scripts.generate_cnn_temporal_sample import sample_parameters
from tests.service.cnn_publication_support import body
from tests.service.test_cnn_api import _request, _wait
from tests.service.test_cnn_design import apply_definition
from tests.service.test_cnn_resume import _data


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: pytest.fail("CPU-only test"))


@pytest.fixture(scope="module", params=[False, True], ids=["builtin", "custom"])
def trained_source(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("cnn-temporal-source")
    data = _data(root / "data.npz")
    body = _request(data)
    parameters = body["recipe_snapshot"]["nodes"][0]["parameters"]
    parameters.update(input_variables=["temperature", "pressure"], output_variables=["mean_temperature", "mean_pressure"],
                      grid_height=3, grid_width=4, epochs=1)
    if request.param:
        apply_definition(parameters)
    with TestClient(create_app(jobs_dir=root / "jobs")) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]
        info = _wait(client, job_id)
        assert info["status"] == "succeeded", info
    return root / "jobs" / job_id


@pytest.fixture
def source(tmp_path, trained_source):
    target = tmp_path / "jobs" / trained_source.name
    shutil.copytree(trained_source, target)
    # Test-only relocated owned job. Update absolute manifest paths, not hashes
    # of model files; this is not a migration feature of the service.
    for path in (target / "stages").glob("*.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        def relocate(item):
            if isinstance(item, dict):
                return {key: relocate(v) for key, v in item.items()}
            if isinstance(item, list):
                return [relocate(v) for v in item]
            if isinstance(item, str):
                return item.replace(str(trained_source), str(target)).replace(trained_source.as_uri(), target.as_uri())
            return item
        path.write_text(json.dumps(relocate(value)), encoding="utf-8")
    return target


def files(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def test_real_source_owned_encoder_identity_and_rng(source, tmp_path):
    request = body(tmp_path)
    digest = request["artifact"]["checksum"].split(":")[-1]
    before, rng = files(source), torch.get_rng_state().clone()
    encoder, evidence = load_cnn_temporal_source(source, sample_parameters(), digest)
    assert torch.equal(rng, torch.get_rng_state())
    assert files(source) == before and evidence["source_weights_verified"]
    assert not evidence["encoder_data_independence_verified"] and evidence["production_training_supported"]
    assert evidence["feature_contract"]["weights_verified"] is False  # structure subreport stays structure-only
    again, other = load_cnn_temporal_source(source, sample_parameters(), digest, expected_source_identity=evidence["source_identity"])
    assert evidence == other
    x = torch.zeros(2, 24)
    torch.testing.assert_close(encoder(x), again(x), rtol=0, atol=0)
    assert all(not p.requires_grad for p in encoder.parameters())
    snapshot = torch.load(source / "cnn/cnn_field.pt", weights_only=True)
    from dsnnml.models.cnn_designed import build_cnn_model
    original = build_cnn_model(snapshot["parameters"]).eval()
    original.load_state_dict(snapshot["state_dict"])
    expected = original.encode((x.reshape(2, 2, 3, 4) - snapshot["input_mean"][None, :, None, None]) / snapshot["input_scale"][None, :, None, None])
    torch.testing.assert_close(encoder(x), expected, rtol=0, atol=0)
    assert files(source) == before


def test_public_source_preview_real_child_pins_and_never_submits(trained_source, tmp_path):
    source = trained_source  # Keep the actual service repository, not a relocated fixture without its Run index.
    request = body(tmp_path)
    before = files(source)
    with TestClient(create_app(jobs_dir=source.parent)) as client:
        endpoint = f"/jobs/{source.name}/cnn-temporal-source/validate"
        response = client.post(endpoint, json=request)
        assert response.status_code == 200 and response.json()["valid"], response.text
        report = response.json()["report"]
        assert report["data"]["window_counts"] == {"train": 6, "validation": 3, "test": 3}
        assert response.json()["production_training_supported"]
        pinned = {**request, "expected_source_identity": report["source"]["source_identity"]}
        assert client.post(endpoint, json=pinned).json()["report"] == report
        assert len(client.get("/jobs").json()["jobs"]) == 1
        assert client.post(endpoint, json={**request, "expected_source_identity": "bad"}).status_code == 422
        assert client.post(endpoint, json={**request, "checkpoint_path": "arbitrary.pt"}).status_code == 422
        assert client.post("/jobs/absent/cnn-temporal-source/validate", json=request).status_code == 404
        invalid = client.post(endpoint, json={**request, "expected_source_identity": "0" * 64}).json()
        assert not invalid["valid"] and invalid["error_items"][0]["code"] == "CNN_TEMPORAL_SOURCE_INVALID"
        assert str(source) not in json.dumps(invalid)
    assert files(source) == before


def test_identity_changes_with_statistics_and_binding_changes_with_window(source, tmp_path):
    request = body(tmp_path)
    first = _validate({"parent": str(source), "body": request})
    assert first["valid"]
    first_report = first["report"]
    request["parameters"]["stride"] = 2
    second = _validate({"parent": str(source), "body": request})["report"]
    assert second["source"]["source_identity"] == first_report["source"]["source_identity"]
    assert second["binding_identity"] != first_report["binding_identity"]
    path = source / "cnn/cnn_field.pt"
    payload = torch.load(path, weights_only=True)
    payload["input_mean"].add_(1)
    torch.save(payload, path)
    stage_path = next((source / "stages").glob("*.json"))
    manifest = json.loads(stage_path.read_text(encoding="utf-8"))
    manifest["artifact_integrity"]["checkpoint"].update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), size_bytes=path.stat().st_size)
    stage_path.write_text(json.dumps(manifest), encoding="utf-8")
    changed = _validate({"parent": str(source), "body": request})
    assert changed["valid"] and changed["report"]["source"]["source_identity"] != first_report["source"]["source_identity"]
    request["expected_source_identity"] = first_report["source"]["source_identity"]
    assert not _validate({"parent": str(source), "body": request})["valid"]


def test_evidence_change_during_decode_cannot_pass(source, tmp_path, monkeypatch):
    import dsnnml.service.cnn_temporal_source as module
    original = module._read_file
    count = 0
    def read(path, *args, **kwargs):
        nonlocal count
        result = original(path, *args, **kwargs)
        if path.name == "order.json":
            count += 1
            if count == 2:
                return result + b" "
        return result
    monkeypatch.setattr(module, "_read_file", read)
    assert not _validate({"parent": str(source), "body": body(tmp_path)})["valid"]
    assert count == 2


@pytest.mark.parametrize("fault", ["failed", "job_id", "no_stage", "stage_hash", "stage_status", "stage_node",
    "snapshot_bytes", "onnx_bytes", "order_axes", "hpo", "stage_fingerprint", "expected_identity", "same_dataset",
    "target_input_order", "target_grid"])
def test_invalid_or_stale_source_is_rejected(source, tmp_path, fault):
    request = body(tmp_path)
    stage_path = next((source / "stages").glob("*.json"))
    if fault in {"failed", "job_id"}:
        path = source / "status.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        value["status" if fault == "failed" else "job_id"] = "failed" if fault == "failed" else "wrong"
        path.write_text(json.dumps(value), encoding="utf-8")
    elif fault == "no_stage":
        stage_path.unlink()
    elif fault.startswith("stage_"):
        value = json.loads(stage_path.read_text(encoding="utf-8"))
        if fault == "stage_hash":
            value["artifact_integrity"]["checkpoint"]["sha256"] = "0" * 64
        else:
            value[{"stage_status": "status", "stage_node": "node_id", "stage_fingerprint": "execution_fingerprint"}[fault]] = "bad"
        stage_path.write_text(json.dumps(value), encoding="utf-8")
    elif fault in {"snapshot_bytes", "onnx_bytes"}:
        path = source / ("cnn/cnn_field.pt" if fault == "snapshot_bytes" else "onnx/blackbox_step.onnx")
        path.write_bytes(b"corrupt")
    elif fault in {"order_axes", "hpo"}:
        path = source / "order.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        params = value["recipe_snapshot"]["nodes"][0]["parameters"]
        if fault == "hpo":
            params["hpo"] = {}
        else:
            params["input_variables"].reverse()
        path.write_text(json.dumps(value), encoding="utf-8")
    elif fault == "target_input_order":
        request["parameters"]["input_variables"].reverse()
    elif fault == "target_grid":
        request["parameters"]["grid_height"] = 4
    elif fault == "expected_identity":
        request["expected_source_identity"] = "0" * 64
    if fault == "same_dataset":
        digest = torch.load(source / "cnn/cnn_field.pt", weights_only=True)["dataset_sha256"]
        with pytest.raises(ValueError, match="new dataset"):
            load_cnn_temporal_source(source, request["parameters"], digest)
    else:
        result = _validate({"parent": str(source), "body": request})
        assert not result["valid"] and result["report"] is None
        assert result["error_items"][0]["code"] == "CNN_TEMPORAL_SOURCE_INVALID"


@pytest.mark.parametrize("fault", ["config", "parameters", "head_nan", "scale", "dtype", "snapshot_node"])
def test_invalid_payload_rejected_even_when_file_hashes_are_refreshed(source, tmp_path, fault):
    path = source / "cnn/cnn_field.pt"
    payload = torch.load(path, weights_only=True)
    if fault == "config":
        payload["config"]["in_channels"] = 3
    elif fault == "parameters":
        payload["parameters"]["seed"] += 1
    elif fault == "head_nan":
        next(value for key, value in payload["state_dict"].items() if key.startswith("head.")).fill_(float("nan"))
    elif fault == "scale":
        payload["input_scale"][0] = 0
    elif fault == "dtype":
        key = next(iter(payload["state_dict"]))
        payload["state_dict"][key] = payload["state_dict"][key].double()
    else:
        payload["node_id"] = "wrong"
    torch.save(payload, path)
    stage_path = next((source / "stages").glob("*.json"))
    manifest = json.loads(stage_path.read_text(encoding="utf-8"))
    manifest["artifact_integrity"]["checkpoint"].update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), size_bytes=path.stat().st_size)
    stage_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert not _validate({"parent": str(source), "body": body(tmp_path)})["valid"]


@pytest.mark.parametrize("fault", ["timeout", "exit", "missing", "invalid", "busy", "large"])
def test_preview_supervisor_fails_closed_and_releases_slot(tmp_path, monkeypatch, fault):
    import dsnnml.service.cnn_temporal_source_validation as module
    request = {"artifact": {"artifact_id": "synthetic-supervision-input"}, "parameters": {}}
    original_popen = subprocess.Popen
    def worker_command(args):
        if "dsnnml.service.cnn_temporal_source_validation" in args:
            # Fault at the actual process boundary on both platforms. Do not
            # fabricate exit/ownership receipts or depend on run() being used.
            program = "import sys,time,pathlib; sys.stdin.buffer.read(); "
            program += {"timeout": "time.sleep(2)", "exit": "sys.exit(1)",
                        "invalid": "pathlib.Path(sys.argv[1]).write_text('{}')"
                        }.get(fault, "sys.exit(0)")
            args = [sys.executable, "-B", "-c", program, args[-1]]
        return args
    def popen(args, **kwargs):
        if any(str(arg).endswith("_linux_preview_guardian.py") for arg in args):
            # Same OS-launch fault, now inside the private Linux guardian.
            # Do not mock the supervisor or manufacture its stopped proof.
            spec_path = Path(args[-2])
            spec = json.loads(spec_path.read_text())
            spec["command"] = worker_command(spec["command"])
            spec_path.write_text(json.dumps(spec))
        else:
            args = worker_command(args)
        return original_popen(args, **kwargs)
    monkeypatch.setattr(subprocess, "Popen", popen)
    if fault == "timeout":
        monkeypatch.setattr(module, "TIMEOUT_SECONDS", .05)
    if fault == "busy":
        assert module._SLOT.acquire(blocking=False)
    if fault == "large":
        request["extra"] = "x" * module.MAX_REQUEST_BYTES
    try:
        result = cnn_temporal_source_report(tmp_path / "source", request)
    finally:
        if fault == "busy":
            module._SLOT.release()
    assert not result["valid"] and result["report"] is None
    assert result["error_items"][0]["code"] == {
        "timeout": "CNN_TEMPORAL_SOURCE_TIMEOUT", "busy": "CNN_TEMPORAL_SOURCE_BUSY", "large": "CNN_TEMPORAL_SOURCE_TOO_LARGE"
    }.get(fault, "CNN_TEMPORAL_SOURCE_FAILED")
    assert module._SLOT.acquire(blocking=False)
    module._SLOT.release()


def test_actual_timeout_joins_child_and_removes_temporary_report(tmp_path, monkeypatch):
    import dsnnml.service.cnn_temporal_source_validation as module
    processes = []
    original_popen = subprocess.Popen
    original_tempdir = module.tempfile.TemporaryDirectory
    def popen(*args, **kwargs):
        child = original_popen(*args, **kwargs)
        processes.append(child)
        return child
    monkeypatch.setattr(module.subprocess, "Popen", popen)
    monkeypatch.setattr(module.tempfile, "TemporaryDirectory", lambda **kwargs: original_tempdir(dir=tmp_path, **kwargs))
    monkeypatch.setattr(module, "TIMEOUT_SECONDS", .001)
    result = cnn_temporal_source_report(tmp_path / "source",
        {"artifact": {"artifact_id": "synthetic-supervision-input"}, "parameters": {}})
    assert result["error_items"][0]["code"] == "CNN_TEMPORAL_SOURCE_TIMEOUT"
    assert len(processes) == 1 and processes[0].poll() is not None
    assert list(tmp_path.iterdir()) == []
