"""Real retry nodes must not read a newly protected direct-source checkpoint."""
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest

from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_managed_joint_progress import failed_candidate as failed_candidate


@pytest.mark.parametrize("failed_candidate", ["thread"], indirect=True)
def test_joint_retry_worker_refuses_progress_protected_after_admission(failed_candidate, tmp_path, monkeypatch):
    _refuses_progress(failed_candidate, tmp_path, monkeypatch)


@pytest.mark.parametrize("failed_candidate", ["thread"], indirect=True)
@pytest.mark.parametrize("closed", ["manifest", "payload"])
def test_joint_retry_worker_refuses_progress_protected_after_close(failed_candidate, tmp_path, monkeypatch, closed):
    _refuses_progress(failed_candidate, tmp_path, monkeypatch, closed=closed)


def _refuses_progress(failed_candidate, tmp_path, monkeypatch, *, closed=None):
    api, jobs, _, source = failed_candidate
    progress = jobs / source / "checkpoints/in_progress"
    payload, = progress.glob("*.pt")
    manifest, = progress.glob("*-resume.json")
    trigger = manifest if closed == "manifest" else payload
    start, faults = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        if not faults:
            with (tmp_path / "candidate-read-fault.json").open("x") as stream:
                json.dump(dict(mode="read_close" if closed else "audit_read", jobs=str(jobs), target=str(progress),
                               parent=source, trigger=str(trigger)), stream)
            if not closed:
                with (progress / ".maintainer-store.json").open("x") as stream:
                    stream.write('{"contract":"unverifiable-synthetic-storage"}')
            faults.append(1)
        return start(process, *args, **kwargs)

    fixture = Path(__file__).parent / "candidate_read_site"
    with monkeypatch.context() as boundary:
        boundary.setenv("DSNNML_TEST_CANDIDATE_READ_ROOT", str(tmp_path))
        boundary.setenv("PYTHONPATH", str(fixture) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        boundary.setattr(BaseProcess, "start", start_process)
        accepted = api.post(f"/jobs/{source}/retry", json={})
        assert accepted.status_code == 202, accepted.text
        retry = accepted.json()["job_id"]
        done = wait_for_job(api, retry)
    assert faults == [1], done
    audit = tmp_path / "protected-file-opens.jsonl"
    assert not audit.exists(), audit.read_text() if audit.exists() else ""
    assert done["status"] == "failed", done
    if closed:
        assert json.loads((tmp_path / "candidate-read-fault-observed.json").read_text()) == {
            "event": "read_close", "file": str(trigger)}
    assert not [e for e in api.get(f"/jobs/{retry}/events").json() if e["event"] == "epoch"]
    assert api.get(f"/jobs/{retry}/model").status_code != 200
    assert len(api.get("/jobs").json()["jobs"]) == 3
