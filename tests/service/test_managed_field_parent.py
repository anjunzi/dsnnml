"""Actual Field candidate workers must refuse protected parent files."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_field_surrogate_cancellation import _dataset


@pytest.fixture
def field_parent(tmp_path):
    source = _dataset(tmp_path / "parent.npz")
    recipe = yaml.safe_load((Path(__file__).resolve().parents[2]
                            / "configs/recipes/field_surrogate_pod_lstm_rbf.yaml").read_text(encoding="utf-8"))
    recipe["nodes"][0]["parameters"].update(n_modes=2, hidden_dims=[4], seq_len=2, epochs=1, batch_size=8, dropout=0.)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        accepted = api.post("/production-orders", json=dict(name="protected field source", device="cpu",
            recipe_snapshot=recipe, requested_delivery_format="onnx",
            data_bindings={"surrogate.training_data": dict(artifact_id="parent-data", uri=str(source),
                                                          kind="dataset", format="npz", version="v1")},
            acceptance_criteria=[], delivery_options=dict(onnx_simplify=False, fmu_readiness_check=False)))
        assert accepted.status_code == 202, accepted.text
        parent = accepted.json()["job_id"]
        done = wait_for_job(api, parent)
        assert done["status"] == "succeeded", done
        stages = api.get(f"/jobs/{parent}/stages").json()
        stage, = stages
    with np.load(source) as arrays:
        changed = {key: arrays[key] for key in arrays.files}
    changed["coarse_fields"][:28] += .05
    path = tmp_path / "new.npz"
    np.savez(path, **changed)
    artifact = dict(artifact_id="new-data", uri=str(path), kind="dataset", format="npz",
        checksum="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(), metadata=dict(dataset_version="v2",
        contract_id="temporal-field-surrogate-v1", condition_variables=["condition_0", "condition_1"], field_variables=["field_0"]))
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (jobs / parent).rglob("*") if p.is_file()}
    before.update({p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (source, path)})
    yield jobs, parent, artifact, stage
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in before.items())


def test_field_candidate_refuses_protected_parent_order(field_parent, tmp_path, monkeypatch):
    _refuses_parent(field_parent, tmp_path, monkeypatch, "order")


@pytest.mark.parametrize("target", ["stages", "native", "onnx"])
def test_field_candidate_refuses_protected_parent_artifact(field_parent, tmp_path, monkeypatch, target):
    _refuses_parent(field_parent, tmp_path, monkeypatch, target)


def test_field_candidate_refuses_native_protection_after_read(field_parent, tmp_path, monkeypatch):
    _refuses_parent(field_parent, tmp_path, monkeypatch, "native", closed="native")


def test_field_candidate_rechecks_parent_after_new_data_read(field_parent, tmp_path, monkeypatch):
    _refuses_parent(field_parent, tmp_path, monkeypatch, "stages", closed="data")


def _refuses_parent(field_parent, tmp_path, monkeypatch, target, *, closed=None):
    jobs, parent, artifact, stage = field_parent
    trigger = jobs / parent / "order.json"
    if target == "stages":
        trigger, = (jobs / parent / "stages").glob("*.json")
    elif target in {"native", "onnx"}:
        trigger = Path(stage["artifacts"]["checkpoint" if target == "native" else "onnx_step_model"])
    directory = trigger.parent
    protected = trigger
    if closed == "data":
        trigger = Path(artifact["uri"])
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        if not armed:
            if closed:
                with (tmp_path / "temporal-read-fault.json").open("x") as stream:
                    json.dump(dict(trigger=str(trigger), protected=str(protected)), stream)
            else:
                with (tmp_path / "candidate-read-fault.json").open("x") as stream:
                    json.dump(dict(mode="audit_read", jobs=str(jobs), parent=parent,
                                   target=str(directory), trigger=str(trigger)), stream)
                with (directory / ".maintainer-store.json").open("x") as stream:
                    stream.write('{"contract":"unverifiable-synthetic-storage"}')
            armed.append(target)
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
            accepted = api.post(f"/jobs/{parent}/candidates", json=dict(artifact=artifact,
                reason="protected field parent", device="cpu", epochs=1, batch_size=8, seed=7, lr=.001))
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            done = wait_for_job(api, child)
            assert armed == [target], done
            if closed:
                assert json.loads((tmp_path / "temporal-read-observed.json").read_text()) == {
                    "trigger": str(trigger), "protected": str(protected)}
            audit = tmp_path / "protected-file-opens.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            assert done["status"] == "failed" and "维护任务卷" in done["error"], done
            assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
            assert api.get(f"/jobs/{child}/model").status_code != 200
