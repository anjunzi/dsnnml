"""Synthetic persisted parent records, real HTTP worker, no trained-model claim."""

import hashlib

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.online_observation_api import OnlineObservationRequest
from tests.service.test_candidate_parent import parent_files
from tests.service.test_online_observation_api import body


def setup_parent(tmp_path):
    request = body(tmp_path)
    jobs = tmp_path / "jobs"
    parent, order, model = parent_files(jobs)
    model.write_bytes((tmp_path / "model.onnx").read_bytes())
    app = create_app(jobs_dir=jobs)
    app.state.manager._orders.upsert_run(parent)
    return app, parent, order, model, request


def test_real_bound_http_and_restart_keep_evidence_and_no_new_runs(tmp_path):
    app, parent, order, model, request = setup_parent(tmp_path)
    before = {p: p.read_bytes() for p in order.parent.rglob("*") if p.is_file()}
    reports = []
    for instance in (app, create_app(jobs_dir=tmp_path / "jobs")):
        with TestClient(instance) as client:
            response = client.post("/online-observations/parents/parent-run/evaluate", json=request)
            assert response.status_code == 200, response.text
            report = response.json()["report"]
            reports.append(report)
            binding = report["parent_binding"]
            assert binding["verified"] and binding["job_id"] == parent["job_id"]
            assert binding["model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
            assert not binding["candidate_admission_verified"]
            assert not binding["physical_output_contract_verified"]
            for flag in ("execution_authorized", "prediction_model_execution_verified", "sample_novelty_verified", "model_format_verified"):
                assert report[flag] is False
            assert len(instance.state.manager.list()) == 1
            assert report["contract"] == "online-parent-bound-observation-assessment-v1"
            from dsnnml.service.online_parent_observation import _digest
            assert _digest({k: v for k, v in report.items() if k != "assessment_identity_sha256"}) == report["assessment_identity_sha256"]
    assert reports[0] == reports[1]
    assert all(p.read_bytes() == raw for p, raw in before.items())


@pytest.mark.parametrize("fault,status,code", [
    ("unknown", 404, "JOB_NOT_FOUND"), ("failed", 409, "PARENT_NOT_SUCCEEDED"),
    ("mismatch", 409, "ONLINE_PARENT_MODEL_MISMATCH"),
    ("missing_checkpoint", 409, "PARENT_ARTIFACT_MISSING"),
    ("hpo", 422, "CANDIDATE_PARENT_UNSUPPORTED"),
])
def test_invalid_parent_never_dispatches(tmp_path, monkeypatch, fault, status, code):
    import json

    from dsnnml.service import online_parent_observation as module

    app, parent, order, model, request = setup_parent(tmp_path)
    job_id = parent["job_id"]
    if fault == "unknown":
        job_id = "missing"
    elif fault == "failed":
        app.state.manager._orders.upsert_run({**parent, "status": "failed"})
    elif fault == "mismatch":
        model.write_bytes(b"different")
    elif fault == "missing_checkpoint":
        (order.parent / "cnn/cnn_field.pt").unlink()
    else:
        data = json.loads(order.read_text())
        data["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"] = {}
        order.write_text(json.dumps(data))
    monkeypatch.setattr(module, "observe_isolated", lambda *a: pytest.fail("invalid parent dispatched"))
    with TestClient(app) as client:
        response = client.post("/online-observations/parents/" + job_id + "/evaluate", json=request)
        assert response.status_code == status, response.text
        assert response.json()["error"]["code"] == code
        assert str(tmp_path) not in response.text
        assert len(app.state.manager.list()) == 1


@pytest.mark.parametrize("changed", ["model", "checkpoint", "order", "run"])
def test_changes_during_assessment_refuse_binding(tmp_path, monkeypatch, changed):
    from dsnnml.service import online_parent_observation as module
    from dsnnml.service.candidate_parent import CandidateParentError

    app, parent, order, model, request = setup_parent(tmp_path)
    def mutate(_):
        if changed == "run":
            app.state.manager._orders.upsert_run({**parent, "device": "changed"})
        else:
            path = {"model": model, "checkpoint": order.parent / "cnn/cnn_field.pt", "order": order}[changed]
            path.write_bytes(path.read_bytes() + b" ")
        return {}  # Must fail provenance before consuming a child report.
    monkeypatch.setattr(module, "observe_isolated", mutate)
    with TestClient(app):
        with pytest.raises(CandidateParentError) as error:
            module.assess_parent_observations(app.state.manager, parent["job_id"], OnlineObservationRequest(**request).model_dump())
        assert error.value.code == "ONLINE_PARENT_CHANGED"


def test_parent_io_failure_is_sanitized_before_worker(tmp_path, monkeypatch):
    from dsnnml.service import online_parent_observation as module

    app, _, _, _, request = setup_parent(tmp_path)
    def fail(*args, **kwargs):
        raise OSError("private disk path and detail")
    monkeypatch.setattr(module, "_read_file", fail)
    monkeypatch.setattr(module, "observe_isolated", lambda *a: pytest.fail("bad source dispatched"))
    with TestClient(app) as client:
        response = client.post("/online-observations/parents/parent-run/evaluate", json=request)
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "PARENT_ARTIFACT_INVALID"
        assert "private disk" not in response.text
