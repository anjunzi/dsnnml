"""Actual Field evaluation refuses model protection after training publication."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_managed_field_data import role_data
from tests.service.test_managed_field_parent import field_parent as field_parent


def test_field_assessment_refuses_late_protected_parent_model(field_parent, tmp_path, monkeypatch):
    _refuses_model(field_parent, tmp_path, monkeypatch, "parent_model")


def test_field_assessment_refuses_late_protected_parent_stage(field_parent, tmp_path, monkeypatch):
    _refuses_model(field_parent, tmp_path, monkeypatch, "parent_stage")


def test_field_evaluation_refuses_candidate_protected_at_publication(field_parent, tmp_path, monkeypatch):
    _refuses_model(field_parent, tmp_path, monkeypatch, "candidate_publish")


def test_field_evaluation_rechecks_model_after_test_data_read(field_parent, tmp_path, monkeypatch):
    _refuses_model(field_parent, tmp_path, monkeypatch, "candidate_data_close")


def test_field_assessment_rechecks_model_after_paired_data_read(field_parent, tmp_path, monkeypatch):
    _refuses_model(field_parent, tmp_path, monkeypatch, "candidate_paired_close")


def test_field_evaluation_refuses_candidate_protected_after_read(field_parent, tmp_path, monkeypatch):
    _refuses_model(field_parent, tmp_path, monkeypatch, "candidate_read_close")


def _refuses_model(field_parent, tmp_path, monkeypatch, target):
    jobs, parent, artifact, stage = field_parent
    protected = Path(stage["artifacts"]["onnx_step_model"])
    if target == "parent_stage":
        protected, = (jobs / parent / "stages").glob("*.json")
    if target.startswith("candidate_"):
        protected = None
    values = role_data(tmp_path, artifact)
    data_role = "retention_data" if target == "candidate_paired_close" else "training"
    before = {Path(value["uri"]): hashlib.sha256(Path(value["uri"]).read_bytes()).hexdigest()
              for value in values.values()}
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        if not armed:
            workspace, = [p for p in jobs.iterdir() if p.is_dir() and p.name != parent and (p / "order.json").is_file()]
            with (tmp_path / "field-model-fault.json").open("x") as stream:
                phase = {"candidate_publish": "publish", "candidate_data_close": "data_close",
                         "candidate_paired_close": "data_close"}.get(target, "candidate_close")
                json.dump(dict(workspace=str(workspace), protected=str(protected) if protected else None,
                               phase=phase, data=values[data_role]["uri"] if phase == "data_close" else None), stream)
            armed.append(workspace)
            with monkeypatch.context() as environment:
                environment.setenv("DSNNML_TEST_FIELD_MODEL_ROOT", str(tmp_path))
                environment.setenv("PYTHONPATH", str(Path(__file__).parent / "field_model_read_site")
                                   + os.pathsep + os.environ.get("PYTHONPATH", ""))
                return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(BaseProcess, "start", start_process)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(f"/jobs/{parent}/candidates", json=dict(artifact=values["training"],
                reason="late protected field model", epochs=1, batch_size=8, device="cpu",
                **({"assessment": {key: values[key] for key in ("retention_data", "adaptation_data")}}
                   if target.startswith("parent_") or target == "candidate_paired_close" else {})))
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            done = wait_for_job(api, child)
            assert armed == [jobs / child]
            published = Path(json.loads((tmp_path / "field-model-published.json").read_text())["path"])
            assert published.is_file() and jobs / child in published.parents and published.suffix == ".onnx"
            assert json.loads((tmp_path / "field-model-observed.json").read_text()) == {
                "trigger": values[data_role]["uri"] if target in {"candidate_data_close", "candidate_paired_close"} else str(published),
                "protected": str(protected or published)}
            audit = tmp_path / "protected-file-opens.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            assert done["status"] == "failed", done
            assert len([e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]) == 1
            assert api.get(f"/jobs/{child}/model").status_code != 200
    progress = jobs / child / "checkpoints/field_candidate_in_progress"
    assert any(progress.glob("*-resume.json")) and any(progress.glob("*.pt"))
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in before.items())
