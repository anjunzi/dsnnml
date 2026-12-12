"""Ordinary Field retry respects protection after actual checkpoint file closure."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.supervised_checkpoint_fault import configure
from tests.service.supervised_checkpoint_fault import runner as supervised_runner
from tests.service.test_field_surrogate_cancellation import _dataset


def test_field_retry_refuses_source_protected_after_loader_close(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, protect=True)


@pytest.mark.parametrize("epoch,protect", [(1, False), (2, False), (2, True)])
def test_field_retry_normal_and_completed_progress(tmp_path, monkeypatch, epoch, protect):
    _execute(tmp_path, monkeypatch, epoch=epoch, protect=protect)


def _execute(tmp_path, monkeypatch, *, protect, epoch=1):
    jobs, control = tmp_path / "jobs", tmp_path / "node-fault.json"
    data = _dataset(tmp_path / "fields.npz")
    recipe = yaml.safe_load((Path(__file__).resolve().parents[2]
                            / "configs/recipes/field_surrogate_pod_lstm_rbf.yaml").read_text(encoding="utf-8"))
    recipe["nodes"][0]["parameters"].update(n_modes=2, hidden_dims=[4], seq_len=2, epochs=2, batch_size=8, dropout=0.)
    ref = dict(artifact_id="data", uri=str(data), kind="dataset", format="npz", version="v1",
               checksum="sha256:" + hashlib.sha256(data.read_bytes()).hexdigest())
    configure(control, mode="batch", epoch=epoch, batches=0, fatal=True,
              message="synthetic field progress saved")
    with TestClient(create_app(jobs_dir=jobs, runner=supervised_runner(control))) as api:
        accepted = api.post("/production-orders", json=dict(name="protected field source", device="cpu",
            recipe_snapshot=recipe, data_bindings={"surrogate.training_data": ref}, initialization_policy="fresh",
            requested_delivery_format="onnx",
            delivery_options=dict(onnx_simplify=False, fmu_readiness_check=False)))
        assert accepted.status_code == 202, accepted.text
        source = accepted.json()["job_id"]
        done = wait_for_job(api, source)
        assert done["status"] == "failed" and "field progress saved" in done["error"], done
    source_root = jobs / source
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_root.rglob("*") if p.is_file()}
    original[data] = hashlib.sha256(data.read_bytes()).hexdigest()
    progress = source_root / "checkpoints/in_progress"
    manifest, = progress.glob("*-resume.json")
    payload = progress / json.loads(manifest.read_text())["checkpoint_file"]
    start, armed = BaseProcess.start, []

    def launch(process, *args, **kwargs):
        for workspace in jobs.iterdir():
            if not workspace.is_dir() or workspace.name == source or not (workspace / "order.json").is_file():
                continue
            stages = [json.loads(p.read_text()) for p in (workspace / "stages").glob("*.json")]
            if not armed and any(s["component"] == "FieldSurrogate" and s["status"] == "running" for s in stages):
                with (tmp_path / "load-close-fault.json").open("x") as stream:
                    json.dump(dict(target=str(payload), protect=protect), stream)
                armed.append(workspace)
                with monkeypatch.context() as environment:
                    environment.setenv("DSNNML_TEST_LOAD_CLOSE_ROOT", str(tmp_path))
                    environment.setenv("PYTHONPATH", str(Path(__file__).parent / "checkpoint_load_close_site")
                                       + os.pathsep + os.environ.get("PYTHONPATH", ""))
                    return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(BaseProcess, "start", launch)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(f"/jobs/{source}/retry", json={})
            assert accepted.status_code == 202, accepted.text
            target = accepted.json()["job_id"]
            done = wait_for_job(api, target)
            assert armed == [jobs / target], done
            assert api.get(f"/jobs/{target}/stages").json()[0]["execution_runtime"]["executor"] == "node_process"
            observed = json.loads((tmp_path / "load-close-observed.json").read_text())
            assert observed["file"] == str(payload) and observed["read_calls"] > 0 and observed["stream_closed"]
            assert observed["protected"] is protect
            assert not (tmp_path / "protected-file-opens.jsonl").exists()
            if protect:
                assert done["status"] == "failed" and "维护任务卷" in done["error"], done
                assert not [e for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
                assert not list((jobs / target / "checkpoints/in_progress").glob("*.pt"))
                assert api.get(f"/jobs/{target}/model").status_code != 200
            else:
                assert done["status"] == "succeeded", done
                assert done["summary"]["resumed_from_epoch"] == epoch, done
                assert done["summary"]["resume_source_job_id"] == source, done
                assert api.get(f"/jobs/{target}/card").json()["training"]["resumed_from_epoch"] == epoch
                assert [e["epoch"] for e in api.get(f"/jobs/{target}/events").json()
                        if e["event"] == "epoch"] == list(range(epoch + 1, 3))
                assert api.get(f"/jobs/{target}/model").status_code == 200
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


