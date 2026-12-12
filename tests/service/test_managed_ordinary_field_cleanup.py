"""Ordinary Field delivery must not clear progress that became protected."""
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


def test_ordinary_field_refuses_protected_progress_after_metadata_publication(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="metadata_close")


def test_ordinary_field_rechecks_protection_after_cleanup_manifest_read(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="manifest_close")


def test_ordinary_field_unprotected_delivery_still_cleans_own_progress(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="normal")


def _execute(tmp_path, monkeypatch, *, phase):
    source = _dataset(tmp_path / "fields.npz")
    original_data = hashlib.sha256(source.read_bytes()).hexdigest()
    recipe = yaml.safe_load((Path(__file__).resolve().parents[2]
                            / "configs/recipes/field_surrogate_pod_lstm_rbf.yaml").read_text(encoding="utf-8"))
    recipe["nodes"][0]["parameters"].update(n_modes=2, hidden_dims=[4], seq_len=2, epochs=1, batch_size=8, dropout=0.)
    jobs = tmp_path / "jobs"
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        if not armed:
            workspace, = [p for p in jobs.iterdir() if p.is_dir() and (p / "order.json").is_file()]
            with (tmp_path / "ordinary-cleanup-fault.json").open("x") as stream:
                json.dump(dict(workspace=str(workspace), phase=phase), stream)
            armed.append(workspace)
            with monkeypatch.context() as environment:
                environment.setenv("DSNNML_TEST_ORDINARY_CLEANUP_ROOT", str(tmp_path))
                environment.setenv("PYTHONPATH", str(Path(__file__).parent / "ordinary_cleanup_site")
                                   + os.pathsep + os.environ.get("PYTHONPATH", ""))
                return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(BaseProcess, "start", start_process)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post("/production-orders", json=dict(name="ordinary protected cleanup", device="cpu",
                recipe_snapshot=recipe, requested_delivery_format="onnx",
                data_bindings={"surrogate.training_data": dict(artifact_id="data", uri=str(source),
                    kind="dataset", format="npz", version="v1", checksum="sha256:" + original_data)},
                acceptance_criteria=[], delivery_options=dict(onnx_simplify=False, fmu_readiness_check=False)))
            assert accepted.status_code == 202, accepted.text
            run = accepted.json()["job_id"]
            done = wait_for_job(api, run)
            assert armed == [jobs / run]
            observed = json.loads((tmp_path / "ordinary-cleanup-observed.json").read_text())
            audit = tmp_path / "ordinary-cleanup-access.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            assert len([e for e in api.get(f"/jobs/{run}/events").json() if e["event"] == "epoch"]) == 1
            if phase == "normal":
                assert done["status"] == "succeeded", done
                assert api.get(f"/jobs/{run}/model").status_code == 200
            else:
                assert done["status"] == "failed" and "维护任务卷" in done["error"], done
                assert api.get(f"/jobs/{run}/model").status_code != 200
    if phase == "normal":
        assert not (tmp_path / "ordinary-cleanup-protected.json").exists()
        assert all(not Path(path).exists() for path in observed["before"])
    else:
        assert json.loads((tmp_path / "ordinary-cleanup-protected.json").read_text()) == dict(
            phase=phase, progress=str(jobs / run / "checkpoints/in_progress"))
        assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
                   for path, digest in observed["before"].items())
    assert (jobs / run / "inference_metadata.json").is_file()
    assert any((jobs / run / "onnx").glob("*.onnx"))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_data
