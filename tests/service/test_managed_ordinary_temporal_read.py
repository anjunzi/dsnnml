"""Staged temporal retry respects protection after actual checkpoint file closure."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.supervised_checkpoint_fault import configure
from tests.service.supervised_checkpoint_fault import runner as supervised_runner
from tests.service.test_temporal_design_plan import recipe as derived_recipe
from tests.service.test_temporal_field_api import recipe
from tests.service.test_temporal_field_api import source as temporal_source


def test_temporal_retry_refuses_source_protected_after_loader_close(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, protect=True)


@pytest.mark.parametrize("epoch,protect,batch", [
    (1, False, False), (2, False, False), (2, True, False), (0, False, True), (0, True, True),
])
def test_temporal_retry_epoch_completed_and_batch_sources(tmp_path, monkeypatch, epoch, protect, batch):
    _execute(tmp_path, monkeypatch, epoch=epoch, protect=protect, batch=batch)


@pytest.mark.parametrize("epoch,batch", [(1, False), (2, False), (0, True)])
@pytest.mark.parametrize("protect", [False, True])
def test_temporal_saved_components_preserve_source(tmp_path, monkeypatch, epoch, batch, protect):
    _execute(tmp_path, monkeypatch, epoch=epoch, protect=protect, batch=batch, derived=True)


def _execute(tmp_path, monkeypatch, *, protect, epoch=1, batch=False, derived=False):
    jobs, control = tmp_path / "jobs", tmp_path / "node-fault.json"
    artifact = temporal_source(tmp_path)
    data = artifact.local_path()
    body = dict(name="protected temporal source", device="cpu", recipe_snapshot=(derived_recipe if derived else recipe)(),
                data_bindings={"pod.snapshots": artifact.to_dict()}, requested_delivery_format="onnx")
    if batch:
        body["recipe_snapshot"]["nodes"][1]["parameters"].update(checkpoint_interval_batches=1, batch_size=7)
    configure(control, mode="batch", epoch=epoch, batches=1 if batch else 0, fatal=True,
              message="synthetic temporal progress saved")
    with TestClient(create_app(jobs_dir=jobs, runner=supervised_runner(control))) as api:
        accepted = api.post("/production-orders", json=body)
        assert accepted.status_code == 202, accepted.text
        source = accepted.json()["job_id"]
        done = wait_for_job(api, source)
        assert done["status"] == "failed" and "temporal progress saved" in done["error"], done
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
            if not armed and any(s["component"] == "LSTMBlackbox" and s["status"] == "running" for s in stages):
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
            stages = api.get(f"/jobs/{target}/stages").json()
            network, = [s for s in stages if s["component"] == "LSTMBlackbox"]
            assert network["execution_runtime"]["executor"] == "node_process"
            assert any(s["component"] == "PODReducer" and s["status"] == "succeeded" for s in stages)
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
                assert done["summary"]["resumed_from_batch"] == int(batch), done
                assert api.get(f"/jobs/{target}/card").json()["training"]["resumed_from_epoch"] == epoch
                assert [e["epoch"] for e in api.get(f"/jobs/{target}/events").json()
                        if e["event"] == "epoch"] == list(range(epoch + 1, 3))
                assert api.get(f"/jobs/{target}/model").status_code == 200
            assert any(s["component"] == "PODDecoder" and s["status"] == "succeeded" for s in stages) is not protect
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())






