"""Real candidate workers must not inherit stale admission-time read permission."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_cnn_ewc_lifecycle import setup as cnn_inputs
from tests.service.test_lstm_candidate_api import _body
from tests.service.test_lstm_coverage_source import training_request
from tests.service.test_lstm_snapshot_api import _submit
from tests.service.test_managed_candidate_inputs import _separate_inputs


@pytest.mark.parametrize("family", ["lstm", "cnn"])
def test_candidate_worker_rejects_parent_protected_after_admission(tmp_path, monkeypatch, family):
    if family == "cnn":
        training, body, _ = cnn_inputs(tmp_path)
        body.pop("cnn_ewc")
    else:
        training, _ = training_request(tmp_path, "preset")
        body = _body(tmp_path)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent, _ = _submit(api, training)
    source = jobs / parent
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob("*") if p.is_file()}
    native = source / family
    start = BaseProcess.start
    faults = []

    def start_process(process, *args, **kwargs):
        if not faults:
            with (native / ".maintainer-store.json").open("x") as stream:
                stream.write('{"contract":"unverifiable-synthetic-storage"}')
            faults.append(1)
        return start(process, *args, **kwargs)

    with TestClient(create_app(jobs_dir=jobs)) as api:
        with monkeypatch.context() as boundary:
            boundary.setattr(BaseProcess, "start", start_process)
            accepted = api.post(f"/jobs/{parent}/candidates", json=body)
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            terminal = wait_for_job(api, child)
        assert faults == [1]
        assert terminal["status"] == "failed", terminal
        assert "维护任务卷" in terminal["error"], terminal
        assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
        assert api.get(f"/jobs/{child}/model").status_code != 200
        assert len(api.get("/jobs").json()["jobs"]) == 2
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


@pytest.mark.parametrize("family,role", [
    ("lstm", "retention_data"), ("lstm", "adaptation_data"),
    ("cnn", "retention_data"), ("cnn", "adaptation_data"), ("cnn", "old_training_data"),
])
def test_candidate_worker_rejects_data_protected_after_admission(tmp_path, monkeypatch, family, role):
    if family == "cnn":
        training, body, _ = cnn_inputs(tmp_path)
        if role != "old_training_data":
            body.pop("cnn_ewc")
    else:
        training, _ = training_request(tmp_path, "preset")
        body = _body(tmp_path)
    paths = _separate_inputs(tmp_path, body)
    target = paths[role]
    raw = target.read_bytes()
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent, _ = _submit(api, training)
    source = jobs / parent
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob("*") if p.is_file()}
    start = BaseProcess.start
    faults = []

    def start_process(process, *args, **kwargs):
        if not faults:
            with (target.parent / ".maintainer-store.json").open("x") as stream:
                stream.write('{"contract":"unverifiable-synthetic-storage"}')
            faults.append(1)
        return start(process, *args, **kwargs)

    with TestClient(create_app(jobs_dir=jobs)) as api:
        with monkeypatch.context() as boundary:
            boundary.setattr(BaseProcess, "start", start_process)
            accepted = api.post(f"/jobs/{parent}/candidates", json=body)
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            terminal = wait_for_job(api, child)
        assert faults == [1]
        assert terminal["status"] == "failed", terminal
        assert "维护任务卷" in terminal["error"], terminal
        if role == "old_training_data":
            assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
        assert api.get(f"/jobs/{child}/model").status_code != 200
        assert len(api.get("/jobs").json()["jobs"]) == 2
    assert target.read_bytes() == raw
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


@pytest.mark.parametrize("family,role", [
    ("lstm", "parent_model"), ("cnn", "parent_model"),
    ("lstm", "retention_data"), ("cnn", "adaptation_data"),
])
def test_candidate_refuses_changed_read_boundary_after_real_epoch(tmp_path, monkeypatch, family, role):
    if family == "cnn":
        training, body, _ = cnn_inputs(tmp_path)
        body.pop("cnn_ewc")
    else:
        training, _ = training_request(tmp_path, "preset")
        body = _body(tmp_path)
    paths = _separate_inputs(tmp_path, body)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent, _ = _submit(api, training)
    source = jobs / parent
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob("*") if p.is_file()}
    data_bytes = {p: p.read_bytes() for p in paths.values()}
    target = source / "onnx" if role == "parent_model" else paths[role].parent
    with (tmp_path / "candidate-read-fault.json").open("x") as stream:
        json.dump(dict(jobs=str(jobs), target=str(target), parent=parent), stream)
    fixture = Path(__file__).parent / "candidate_read_site"
    with monkeypatch.context() as environment:
        environment.setenv("DSNNML_TEST_CANDIDATE_READ_ROOT", str(tmp_path))
        environment.setenv("PYTHONPATH", str(fixture) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(f"/jobs/{parent}/candidates", json=body)
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            terminal = wait_for_job(api, child)
            observed = json.loads((tmp_path / "candidate-read-fault-observed.json").read_text())
            assert observed == dict(run_id=child, completed_epoch=1)
            assert terminal["status"] == "failed", terminal
            assert "维护任务卷" in terminal["error"], terminal
            assert api.get(f"/jobs/{child}/model").status_code != 200
            assert len(api.get("/jobs").json()["jobs"]) == 2
    assert any((jobs / child / "checkpoints/in_progress").glob("*-resume.json"))
    assert all(p.read_bytes() == raw for p, raw in data_bytes.items())
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


@pytest.mark.parametrize("family,protected", [
    ("lstm", "native"), ("cnn", "native"),
    ("lstm", "earlier_model"), ("cnn", "earlier_model"),
    ("lstm", "assessment"), ("cnn", "ewc"),
    ("lstm", "earlier_assessment"), ("cnn", "earlier_assessment"),
])
def test_worker_rechecks_boundaries_after_file_reads(tmp_path, monkeypatch, family, protected):
    if family == "cnn":
        training, body, _ = cnn_inputs(tmp_path)
        if protected != "ewc":
            body.pop("cnn_ewc")
    else:
        training, _ = training_request(tmp_path, "preset")
        body = _body(tmp_path)
    paths = _separate_inputs(tmp_path, body)
    data_bytes = {p: p.read_bytes() for p in paths.values()}
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent, _ = _submit(api, training)
    source = jobs / parent
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob("*") if p.is_file()}
    if protected in {"assessment", "ewc", "earlier_assessment"}:
        role = "old_training_data" if protected == "ewc" else "retention_data"
        trigger = paths["adaptation_data" if protected == "earlier_assessment" else role]
        target = paths["retention_data"].parent if protected == "earlier_assessment" else trigger.parent
    else:
        trigger = source / ("cnn/cnn_field.pt" if family == "cnn" else "lstm/lstm_blackbox.pt")
        target = source / "onnx" if protected == "earlier_model" else trigger.parent
    with (tmp_path / "candidate-read-fault.json").open("x") as stream:
        settings = dict(jobs=str(jobs), target=str(target), parent=parent,
                        mode="read_close", trigger=str(trigger))
        if protected == "earlier_assessment":
            settings.update(mode="cross_role", triggers=[str(paths[role]) for role in ("retention_data", "adaptation_data")])
        json.dump(settings, stream)
    fixture = Path(__file__).parent / "candidate_read_site"
    with monkeypatch.context() as environment:
        environment.setenv("DSNNML_TEST_CANDIDATE_READ_ROOT", str(tmp_path))
        environment.setenv("PYTHONPATH", str(fixture) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(f"/jobs/{parent}/candidates", json=body)
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            terminal = wait_for_job(api, child)
            observed = json.loads((tmp_path / "candidate-read-fault-observed.json").read_text())
            if protected == "earlier_assessment":
                assert observed["event"] == "cross_role"
                assert {observed["file"], observed["protected"]} == set(settings["triggers"])
            else:
                assert observed == dict(event="read_close", file=str(trigger))
            assert terminal["status"] == "failed", terminal
            assert "维护任务卷" in terminal["error"], terminal
            assert api.get(f"/jobs/{child}/model").status_code != 200
            assert len(api.get("/jobs").json()["jobs"]) == 2
    assert all(p.read_bytes() == raw for p, raw in data_bytes.items())
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())
