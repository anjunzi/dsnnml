"""Real Field candidate data access, with isolated per-role synthetic files."""
import copy
import hashlib
import json
import os
import shutil
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_managed_field_parent import field_parent as field_parent


def role_data(tmp_path, artifact):
    values = {}
    for role in ("training", "retention_data", "adaptation_data"):
        directory = tmp_path / role
        directory.mkdir()
        path = directory / "data.npz"
        shutil.copyfile(artifact["uri"], path)
        values[role] = copy.deepcopy(artifact)
        values[role]["uri"] = str(path)
        values[role]["artifact_id"] = role
    return values


def test_field_training_data_protected_after_admission_is_not_read(field_parent, tmp_path, monkeypatch):
    _refuses_data(field_parent, tmp_path, monkeypatch, "training")


@pytest.mark.parametrize("role", ["retention_data", "adaptation_data"])
def test_field_assessment_data_protected_after_admission_is_not_read(field_parent, tmp_path, monkeypatch, role):
    _refuses_data(field_parent, tmp_path, monkeypatch, role)


@pytest.mark.parametrize("role", ["training", "retention_data", "adaptation_data"])
def test_field_data_protected_after_digest_is_not_reopened(field_parent, tmp_path, monkeypatch, role):
    _refuses_data(field_parent, tmp_path, monkeypatch, role, closed=True)


def test_field_preparation_rechecks_earlier_assessment_role(field_parent, tmp_path, monkeypatch):
    _refuses_cross_role(field_parent, tmp_path, monkeypatch, "preparation")


def test_field_evaluation_rechecks_earlier_assessment_role(field_parent, tmp_path, monkeypatch):
    _refuses_cross_role(field_parent, tmp_path, monkeypatch, "evaluation")


def _refuses_cross_role(field_parent, tmp_path, monkeypatch, phase):
    jobs, parent, artifact, _ = field_parent
    values = role_data(tmp_path, artifact)
    paths = {key: Path(value["uri"]) for key, value in values.items()}
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths.values()}
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        if not armed:
            workspace, = [p for p in jobs.iterdir() if p.is_dir() and p.name != parent and (p / "order.json").is_file()]
            with (tmp_path / "field-role-fault.json").open("x") as stream:
                json.dump(dict(workspace=str(workspace), phase=phase,
                               paths=[str(paths[key]) for key in ("retention_data", "adaptation_data")]), stream)
            armed.append(workspace)
            with monkeypatch.context() as environment:
                environment.setenv("DSNNML_TEST_FIELD_ROLE_ROOT", str(tmp_path))
                environment.setenv("PYTHONPATH", str(Path(__file__).parent / "field_role_site")
                                   + os.pathsep + os.environ.get("PYTHONPATH", ""))
                return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(BaseProcess, "start", start_process)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(f"/jobs/{parent}/candidates", json=dict(artifact=values["training"],
                reason="cross-role field protection", epochs=1, batch_size=8, device="cpu",
                assessment={key: values[key] for key in ("retention_data", "adaptation_data")}))
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            done = wait_for_job(api, child)
            assert armed == [jobs / child]
            observed = json.loads((tmp_path / "field-role-observed.json").read_text())
            assert observed == dict(phase=phase, first=str(paths["retention_data"]), second=str(paths["adaptation_data"]))
            if phase == "evaluation":
                published = Path(json.loads((tmp_path / "field-role-published.json").read_text())["path"])
                assert published.is_file() and jobs / child in published.parents and published.suffix == ".onnx"
            assert done["status"] == "failed", done
            epochs = [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
            assert len(epochs) == int(phase == "evaluation"), epochs
            assert api.get(f"/jobs/{child}/model").status_code != 200
    if phase == "evaluation":
        progress = jobs / child / "checkpoints/field_candidate_in_progress"
        assert any(progress.glob("*-resume.json")) and any(progress.glob("*.pt"))
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in before.items())


def _refuses_data(field_parent, tmp_path, monkeypatch, role, *, closed=False):
    jobs, parent, artifact, _ = field_parent
    values = role_data(tmp_path, artifact)
    paths = {key: Path(value["uri"]) for key, value in values.items()}
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths.values()}
    trigger = paths[role]
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        if not armed:
            if closed:
                with (tmp_path / "temporal-read-fault.json").open("x") as stream:
                    json.dump(dict(trigger=str(trigger), protected=str(trigger)), stream)
            else:
                with (tmp_path / "candidate-read-fault.json").open("x") as stream:
                    json.dump(dict(mode="audit_read", jobs=str(jobs), parent=parent,
                                   target=str(trigger.parent), trigger=str(trigger)), stream)
                with (trigger.parent / ".maintainer-store.json").open("x") as stream:
                    stream.write('{"contract":"unverifiable-synthetic-storage"}')
            armed.append(role)
            with monkeypatch.context() as environment:
                environment.setenv("DSNNML_TEST_TEMPORAL_READ_ROOT" if closed else "DSNNML_TEST_CANDIDATE_READ_ROOT",
                                   str(tmp_path))
                environment.setenv("PYTHONPATH", str(Path(__file__).parent / ("temporal_read_site" if closed else "candidate_read_site"))
                                   + os.pathsep + os.environ.get("PYTHONPATH", ""))
                return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(BaseProcess, "start", start_process)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(f"/jobs/{parent}/candidates", json=dict(artifact=values["training"],
                reason="protected field data", epochs=1, batch_size=8, device="cpu",
                assessment={key: values[key] for key in ("retention_data", "adaptation_data")}))
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            done = wait_for_job(api, child)
            assert armed == [role], done
            if closed:
                assert json.loads((tmp_path / "temporal-read-observed.json").read_text()) == {
                    "trigger": str(trigger), "protected": str(trigger)}
            audit = tmp_path / "protected-file-opens.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            assert done["status"] == "failed", done
            assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
            assert api.get(f"/jobs/{child}/model").status_code != 200
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in before.items())
