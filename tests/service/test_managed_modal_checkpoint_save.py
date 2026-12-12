"""Modal production refuses protected progress writes without losing evidence."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_modal_production import graph
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_modal_dataset import artifact


def test_modal_save_refuses_protection_after_payload_close(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="payload_close")


@pytest.mark.parametrize("phase", ["payload_published", "manifest_close", "prune_scan", "normal"])
def test_modal_save_boundaries_and_normal_delivery(tmp_path, monkeypatch, phase):
    _execute(tmp_path, monkeypatch, phase=phase)


@pytest.mark.parametrize("phase", ["training_finished", "training_finished_normal"])
def test_modal_successful_delivery_retains_newly_protected_progress(tmp_path, monkeypatch, phase):
    _execute(tmp_path, monkeypatch, phase=phase)


def _execute(tmp_path, monkeypatch, *, phase):
    jobs = tmp_path / "jobs"
    recipe = graph()
    recipe["nodes"][0]["parameters"].update(hidden=4, epochs=2, batch_size=2)
    ref = artifact(tmp_path)
    data = tmp_path / "modal.npz"
    before_data = hashlib.sha256(data.read_bytes()).hexdigest()
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        for workspace in jobs.iterdir():
            if not workspace.is_dir() or not (workspace / "order.json").is_file():
                continue
            stages = [json.loads(p.read_text()) for p in (workspace / "stages").glob("*.json")]
            if not armed and any(s["component"] == "ModalTruncationCompensator" and s["status"] == "running" for s in stages):
                with (tmp_path / "checkpoint-save-fault.json").open("x") as stream:
                    json.dump(dict(workspace=str(workspace), phase=phase, progress_name="modal_in_progress"), stream)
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
            accepted = api.post("/production-orders", json=dict(name="protected modal progress", device="cpu",
                recipe_snapshot=recipe, data_bindings={"modal.training_data": ref}, initialization_policy="fresh",
                requested_delivery_format="onnx"))
            assert accepted.status_code == 202, accepted.text
            run = accepted.json()["job_id"]
            done = wait_for_job(api, run)
            assert armed == [jobs / run], done
            observed = json.loads((tmp_path / "checkpoint-save-observed.json").read_text())
            audit = tmp_path / "checkpoint-save-access.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            successful = phase in {"normal", "training_finished", "training_finished_normal"}
            events = api.get(f"/jobs/{run}/events").json()
            expected = [1, 2] if successful or phase == "prune_scan" else [1]
            assert [e["epoch"] for e in events if e["event"] == "epoch"] == expected
            assert any(e["event"] == "run_end" and e.get("phase") == "training" for e in events) == successful
            if successful:
                assert done["status"] == "succeeded", done
                assert api.get(f"/jobs/{run}/model").status_code == 200
                card = api.get(f"/jobs/{run}/card").json()
                assert card["training"]["resumed_from_epoch"] == 0
            else:
                assert done["status"] == "failed" and "维护任务卷" in done["error"], done
                assert api.get(f"/jobs/{run}/model").status_code != 200
    if phase in {"normal", "training_finished_normal"}:
        assert all(not Path(p).exists() for p in observed["before"])
        assert not list((jobs / run / "modal/in_progress").glob("*.pt"))
        assert not list((jobs / run / "modal/in_progress").glob("*-resume.json"))
    else:
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == value for p, value in observed["before"].items())
    if phase == "prune_scan":
        assert len([p for p in observed["before"] if p.endswith(".pt")]) == 2
    assert hashlib.sha256(data.read_bytes()).hexdigest() == before_data
