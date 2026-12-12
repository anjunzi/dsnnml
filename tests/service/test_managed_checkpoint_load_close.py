"""Actual retry workers recheck protection after the native loader closes its file."""
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest

from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_managed_field_parent import field_parent as field_parent
from tests.service.test_managed_field_resume_worker import (
    failed_candidate as field_failed_candidate,  # noqa: F401
)
from tests.service.test_managed_temporal_resume_worker import (
    failed_candidate as temporal_failed_candidate,  # noqa: F401
)


@pytest.mark.parametrize("family", ["temporal", "field"])
@pytest.mark.parametrize("protect", [False, True])
def test_retry_rechecks_checkpoint_after_builtin_file_close(request, tmp_path, monkeypatch, family, protect):
    api, jobs, parent, source = request.getfixturevalue(family + "_failed_candidate")
    progress = jobs / source / "checkpoints" / ("in_progress" if family == "temporal" else "field_candidate_in_progress")
    payload, = progress.glob("*.pt")
    component = "LSTMBlackbox" if family == "temporal" else "FieldSurrogate"
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        running = [p for p in jobs.iterdir() if p.is_dir() and p.name not in {parent, source}
                   and any(s["component"] == component and s["status"] == "running"
                           for s in (json.loads(f.read_text()) for f in (p / "stages").glob("*.json")))]
        if running and not armed:
            workspace, = running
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
        boundary.setattr(BaseProcess, "start", start_process)
        accepted = api.post(f"/jobs/{source}/retry", json={})
        assert accepted.status_code == 202, accepted.text
        retry = accepted.json()["job_id"]
        done = wait_for_job(api, retry)
    assert armed == [jobs / retry], done
    observed = json.loads((tmp_path / "load-close-observed.json").read_text())
    assert observed["file"] == str(payload) and observed["stream_closed"] is True
    assert observed["read_calls"] > 0 and observed["protected"] is protect
    assert not (tmp_path / "protected-file-opens.jsonl").exists()
    assert not [e for e in api.get(f"/jobs/{retry}/events").json() if e["event"] == "epoch"]
    if protect:
        assert done["status"] == "failed" and "维护任务卷" in done["error"], done
        assert api.get(f"/jobs/{retry}/model").status_code != 200
    else:
        assert done["status"] == "succeeded", done
        card = api.get(f"/jobs/{retry}/card").json()
        assert card["training"]["resumed_from_epoch"] == 1, card
        assert api.get(f"/jobs/{retry}/model").status_code == 200
    assert payload.is_file() and any(progress.glob("*-resume.json"))
