"""Candidate admission/queue guards use real CPU executors and HTTP boundaries."""
import hashlib
import json
import os
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path
from threading import Event

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_cnn_ewc_lifecycle import setup as ewc_inputs
from tests.service.test_lstm_candidate_api import _body
from tests.service.test_lstm_coverage_source import training_request
from tests.service.test_lstm_snapshot_api import _submit


def _separate_inputs(root, body):
    paths = {}
    refs = dict(body.get("assessment", {}))
    if body.get("cnn_ewc"):
        refs["old_training_data"] = body["cnn_ewc"]["old_training_data"]
    for role, ref in refs.items():
        source = ArtifactRef.from_value(ref).local_uri_path()
        directory = root / role
        directory.mkdir()
        target = directory / source.name
        shutil.copyfile(source, target)
        ref["uri"] = target.as_uri()
        paths[role] = target
    return paths


@pytest.mark.parametrize("role", ["retention_data", "adaptation_data"])
def test_candidate_submission_rejects_protected_assessment_before_admission(tmp_path, monkeypatch, role):
    request, _ = training_request(tmp_path, "preset")
    body = _body(tmp_path)
    _reject_input(tmp_path, monkeypatch, request, body, role)


@pytest.mark.parametrize("role", ["retention_data", "adaptation_data", "old_training_data"])
def test_ewc_submission_and_preview_reject_protected_inputs(tmp_path, monkeypatch, role):
    request, body, _ = ewc_inputs(tmp_path)
    _reject_input(tmp_path, monkeypatch, request, body, role, preview=role == "old_training_data")


def _reject_input(tmp_path, monkeypatch, request, body, role, *, preview=False):
    paths = _separate_inputs(tmp_path, body)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent, _ = _submit(api, request)
        if preview:
            baseline = api.post(f"/jobs/{parent}/candidates/validate", json=body)
            assert baseline.status_code == 200 and baseline.json()["eligible"], baseline.text
    target = paths[role]
    original = target.read_bytes()
    parent_files = {p: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (jobs / parent).rglob("*") if p.is_file()}
    with (target.parent / ".maintainer-store.json").open("x") as stream:
        stream.write('{"contract":"unverifiable-synthetic-storage"}')
    original_open = Path.open
    original_popen = subprocess.Popen
    reads, launches = [], []

    def open_file(path, *args, **kwargs):
        if path == target and "r" in (args[0] if args else kwargs.get("mode", "r")):
            reads.append(path)
        return original_open(path, *args, **kwargs)

    def launch(*args, **kwargs):
        launches.append(1)
        return original_popen(*args, **kwargs)

    with TestClient(create_app(jobs_dir=jobs)) as api:
        before = api.get("/jobs").json()
        with monkeypatch.context() as boundary:
            boundary.setattr(Path, "open", open_file)
            boundary.setattr(subprocess, "Popen", launch)
            if preview:
                result = api.post(f"/jobs/{parent}/candidates/validate", json=body)
                assert result.status_code == 200 and not result.json()["eligible"], result.text
                assert not result.json()["observed_hashes"]
            response = api.post(f"/jobs/{parent}/candidates", json=body)
        assert response.status_code == 422, response.text
        assert "维护任务卷" in response.text
        assert api.get("/jobs").json() == before
    assert not reads and not launches
    assert target.read_bytes() == original
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in parent_files.items())


@pytest.mark.parametrize("family,role", [
    ("lstm", "retention_data"), ("lstm", "adaptation_data"),
    ("cnn", "old_training_data"), ("lstm", None), ("cnn", None),
])
def test_queued_candidate_rechecks_embedded_inputs_before_training(tmp_path, monkeypatch, family, role):
    if family == "cnn":
        request, body, _ = ewc_inputs(tmp_path)
    else:
        request, _ = training_request(tmp_path, "preset")
        body = _body(tmp_path)
    paths = _separate_inputs(tmp_path, body)
    original_data = {p: p.read_bytes() for p in paths.values()}
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent, _ = _submit(api, request)
    source_files = {p: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (jobs / parent).rglob("*") if p.is_file()}
    ready, release = Event(), Event()
    original_replace = os.replace
    held = []

    def hold_completed_stage(src, dst, *args, **kwargs):
        path = Path(dst)
        hold = (not held and path.parent.name == "stages" and path.parent.parent.parent == jobs
                and path.parent.parent.name != parent
                and json.loads(Path(src).read_bytes()).get("status") == "succeeded")
        result = original_replace(src, dst, *args, **kwargs)
        if hold:
            held.append(path)
            ready.set()
            assert release.wait(40), "synthetic filesystem barrier was not released"
        return result

    with TestClient(create_app(jobs_dir=jobs, max_workers=1)) as api:
        with monkeypatch.context() as boundary:
            boundary.setattr(os, "replace", hold_completed_stage)
            try:
                holder_body = deepcopy(request)
                holder_body.update(name="Independent synthetic queue holder", idempotency_key="holder")
                holder = api.post("/production-orders", json=holder_body)
                assert holder.status_code == 202, holder.text
                assert ready.wait(40), "holder did not reach real stage publication"
                submitted = api.post(f"/jobs/{parent}/candidates", json=body)
                assert submitted.status_code == 202, submitted.text
                child = submitted.json()["job_id"]
                assert api.get(f"/jobs/{child}").json()["status"] == "pending"
                if role:
                    with (paths[role].parent / ".maintainer-store.json").open("x") as stream:
                        stream.write('{"contract":"unverifiable-synthetic-storage"}')
            finally:
                release.set()
            assert wait_for_job(api, holder.json()["job_id"])["status"] == "succeeded"
            terminal = wait_for_job(api, child)
            assert terminal["status"] == ("failed" if role else "succeeded"), terminal
            if role:
                assert "维护任务卷" in terminal["error"]
                assert api.get(f"/jobs/{child}/events").json() == []
                assert api.get(f"/jobs/{child}/model").status_code != 200
            else:
                assert terminal["summary"]["candidate_assessment"]
                assert api.get(f"/jobs/{child}/model").status_code == 200
                if family == "cnn":
                    assert api.get(f"/jobs/{child}/card").json()["training"]["ewc"]["sample_count"] == 3
    with TestClient(create_app(jobs_dir=jobs)) as api:
        assert api.get(f"/jobs/{child}").json()["status"] == terminal["status"]
        if role:
            preview = api.post(f"/jobs/{child}/retry/validate", json={})
            assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
            retry = api.post(f"/jobs/{child}/retry", json={"idempotency_key": "no-silent-training"})
            assert retry.status_code == 409, retry.text
        assert len(api.get("/jobs").json()["jobs"]) == 3
    assert all(p.read_bytes() == raw for p, raw in original_data.items())
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in source_files.items())


@pytest.mark.parametrize("family,role", [("lstm", "retention_data"), ("cnn", "old_training_data")])
def test_retry_rejects_protected_embedded_input_of_recoverable_candidate(tmp_path, monkeypatch, family, role):
    if family == "cnn":
        request, body, _ = ewc_inputs(tmp_path)
    else:
        request, _ = training_request(tmp_path, "preset")
        body = _body(tmp_path)
    paths = _separate_inputs(tmp_path, body)
    jobs = tmp_path / "jobs"
    original_replace = os.replace
    faults = []
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent, _ = _submit(api, request)

        def fail_completed_stage(src, dst, *args, **kwargs):
            path = Path(dst)
            fail = (not faults and path.parent.name == "stages" and path.parent.parent.parent == jobs
                    and path.parent.parent.name != parent
                    and json.loads(Path(src).read_bytes()).get("status") == "succeeded")
            result = original_replace(src, dst, *args, **kwargs)
            if fail:
                faults.append(path)
                raise OSError("synthetic candidate stage publication failure")
            return result

        with monkeypatch.context() as boundary:
            boundary.setattr(os, "replace", fail_completed_stage)
            submitted = api.post(f"/jobs/{parent}/candidates", json=body)
            assert submitted.status_code == 202, submitted.text
            child = submitted.json()["job_id"]
            terminal = wait_for_job(api, child)
            assert terminal["status"] == "failed", terminal
            assert "synthetic candidate stage publication failure" in terminal["error"]
            assert len(faults) == 1
    source_files = {p: hashlib.sha256(p.read_bytes()).hexdigest()
                    for name in (parent, child) for p in (jobs / name).rglob("*") if p.is_file()}
    target = paths[role]
    raw = target.read_bytes()
    with TestClient(create_app(jobs_dir=jobs)) as api:
        url = f"/jobs/{child}/retry"
        baseline = api.post(url + "/validate", json={})
        assert baseline.status_code == 200 and baseline.json()["eligible"], baseline.text
        with (target.parent / ".maintainer-store.json").open("x") as stream:
            stream.write('{"contract":"unverifiable-synthetic-storage"}')
        before = api.get("/jobs").json()
        preview = api.post(url + "/validate", json={})
        assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
        refused = api.post(url, json={"idempotency_key": "protected-candidate-retry"})
        assert refused.status_code == 409, refused.text
        assert api.get("/jobs").json() == before
    assert target.read_bytes() == raw
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in source_files.items())
