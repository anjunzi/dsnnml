"""Candidate HTTP progress saving preserves protected bytes and parent identity."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_managed_field_parent import field_parent as field_parent


def test_field_candidate_save_refuses_payload_close_protection(field_parent, tmp_path, monkeypatch):
    _execute(field_parent, tmp_path, monkeypatch, phase="payload_close")


@pytest.mark.parametrize("phase", ["payload_published", "manifest_close", "prune_scan", "normal"])
def test_field_candidate_save_boundaries_and_normal_delivery(field_parent, tmp_path, monkeypatch, phase):
    _execute(field_parent, tmp_path, monkeypatch, phase=phase)


def _execute(field_parent, tmp_path, monkeypatch, *, phase):
    jobs, parent, artifact, _ = field_parent
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        if not armed:
            workspace, = [p for p in jobs.iterdir() if p.is_dir() and p.name != parent and (p / "order.json").is_file()]
            with (tmp_path / "checkpoint-save-fault.json").open("x") as stream:
                json.dump(dict(workspace=str(workspace), phase=phase,
                               progress_name="field_candidate_in_progress"), stream)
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
            accepted = api.post(f"/jobs/{parent}/candidates", json=dict(artifact=artifact,
                reason="protected candidate checkpoint", device="cpu", epochs=2, batch_size=8, lr=.001, seed=7))
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            done = wait_for_job(api, child)
            assert armed == [jobs / child]
            observed = json.loads((tmp_path / "checkpoint-save-observed.json").read_text())
            audit = tmp_path / "checkpoint-save-access.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            # Candidate epoch events follow checkpoint saving, unlike ordinary
            # Field events. An absent event does not imply no epoch was computed.
            expected_epochs = [1, 2] if phase == "normal" else [1] if phase == "prune_scan" else []
            assert [e["epoch"] for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"] == expected_epochs
            if phase == "normal":
                assert done["status"] == "succeeded", done
                assert api.get(f"/jobs/{child}/model").status_code == 200
            else:
                assert done["status"] == "failed" and "维护任务卷" in done["error"], done
                assert api.get(f"/jobs/{child}/model").status_code != 200
    if phase == "normal":
        assert all(not Path(path).exists() for path in observed["before"])
    else:
        assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
                   for path, digest in observed["before"].items())
        assert not any((jobs / child / "onnx").glob("*.onnx"))
    if phase == "prune_scan":
        assert len([path for path in observed["before"] if path.endswith(".pt")]) == 2
