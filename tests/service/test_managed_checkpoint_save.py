"""HTTP training stops when progress becomes protected during checkpoint save."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_field_surrogate_cancellation import _dataset


def test_checkpoint_save_refuses_protection_after_payload_temporary_close(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="payload_close")


def test_checkpoint_save_refuses_protection_after_manifest_temporary_close(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="manifest_close")


def test_checkpoint_save_refuses_protected_payload_after_publication(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="payload_published")


def test_checkpoint_save_keeps_old_generation_when_protected_during_prune_scan(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="prune_scan")


def test_checkpoint_save_and_prune_without_protection_still_deliver(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="normal")


def _execute(tmp_path, monkeypatch, *, phase):
    source = _dataset(tmp_path / "fields.npz")
    data_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    recipe = yaml.safe_load((Path(__file__).resolve().parents[2]
                            / "configs/recipes/field_surrogate_pod_lstm_rbf.yaml").read_text(encoding="utf-8"))
    recipe["nodes"][0]["parameters"].update(n_modes=2, hidden_dims=[4], seq_len=2, epochs=2, batch_size=8, dropout=0.)
    jobs = tmp_path / "jobs"
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        if not armed:
            workspace, = [p for p in jobs.iterdir() if p.is_dir() and (p / "order.json").is_file()]
            with (tmp_path / "checkpoint-save-fault.json").open("x") as stream:
                json.dump(dict(workspace=str(workspace), phase=phase), stream)
            armed.append(workspace)
            with monkeypatch.context() as environment:
                environment.setenv("DSNNML_TEST_CHECKPOINT_SAVE_ROOT", str(tmp_path))
                environment.setenv("PYTHONPATH", str(Path(__file__).parent / "checkpoint_save_site")
                                   + os.pathsep + os.environ.get("PYTHONPATH", ""))
                return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(BaseProcess, "start", start_process)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post("/production-orders", json=dict(name="protected checkpoint save", device="cpu",
                recipe_snapshot=recipe, requested_delivery_format="onnx",
                data_bindings={"surrogate.training_data": dict(artifact_id="data", uri=str(source), kind="dataset",
                    format="npz", version="v1", checksum="sha256:" + data_digest)},
                acceptance_criteria=[], delivery_options=dict(onnx_simplify=False, fmu_readiness_check=False)))
            assert accepted.status_code == 202, accepted.text
            run = accepted.json()["job_id"]
            done = wait_for_job(api, run)
            assert armed == [jobs / run]
            observed = json.loads((tmp_path / "checkpoint-save-observed.json").read_text())
            audit = tmp_path / "checkpoint-save-access.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            expected_epochs = [1, 2] if phase in {"prune_scan", "normal"} else [1]
            assert [e["epoch"] for e in api.get(f"/jobs/{run}/events").json() if e["event"] == "epoch"] == expected_epochs
            if phase == "normal":
                assert done["status"] == "succeeded", done
                assert api.get(f"/jobs/{run}/model").status_code == 200
            else:
                assert done["status"] == "failed" and "维护任务卷" in done["error"], done
                assert api.get(f"/jobs/{run}/model").status_code != 200
    if phase == "normal":
        assert all(not Path(path).exists() for path in observed["before"])
    else:
        assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
                   for path, digest in observed["before"].items())
        assert not any((jobs / run / "onnx").glob("*.onnx"))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == data_digest
    if phase == "prune_scan":
        assert len([path for path in observed["before"] if path.endswith(".pt")]) == 2
