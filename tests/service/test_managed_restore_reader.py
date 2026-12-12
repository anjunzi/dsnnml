"""LSTM production/retry exercises shared source restore, not private store mocks."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.lstm_acceptance_support import snapshot_request
from tests.service.supervised_checkpoint_fault import configure
from tests.service.supervised_checkpoint_fault import runner as supervised_runner
from tests.service.test_sac_step_reopen import terminal


def test_lstm_retry_refuses_source_protected_after_loader_close(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch)


@pytest.mark.parametrize("protect", [False, True])
def test_lstm_runtime_policy_global_lookup_rechecks_loaded_source(tmp_path, monkeypatch, protect):
    _execute(tmp_path, monkeypatch, global_lookup=True, protect=protect)


def test_lstm_direct_source_without_protection_still_recovers(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, protect=False)


def test_lstm_global_lookup_refuses_protected_candidate_before_index_prune(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, global_lookup=True, phase="index_rows")


def test_lstm_global_lookup_rechecks_protection_after_candidate_identity(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, global_lookup=True, phase="index_identity")


def test_lstm_unprotected_stale_index_keeps_runtime_policy(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, global_lookup=True, phase="index_rows", protect=False)


def _execute(tmp_path, monkeypatch, *, global_lookup=False, protect=True, phase="loader_close"):
    request = snapshot_request(tmp_path, seed=19)
    request.update(device="cpu", initialization_policy="runtime_policy")
    request["recipe_snapshot"]["nodes"][0]["parameters"].update(hidden_dims=[4], seq_len=2)
    jobs, control = tmp_path / "jobs", tmp_path / "node-fault.json"
    configure(control, mode="batch", epoch=1, batches=0, fatal=True, message="synthetic LSTM first epoch saved")
    with TestClient(create_app(jobs_dir=jobs, runner=supervised_runner(control))) as api:
        accepted = api.post("/production-orders", json=request)
        assert accepted.status_code == 202, accepted.text
        source = accepted.json()["job_id"]
        done = terminal(api, source)
        assert done["status"] == "failed" and "LSTM first epoch saved" in done["error"], done
    source_root = jobs / source
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_root.rglob("*") if p.is_file()}
    data = tmp_path / "windows.parquet"
    original[data] = hashlib.sha256(data.read_bytes()).hexdigest()
    payload, = (source_root / "checkpoints/in_progress").glob("*.pt")
    start, armed = BaseProcess.start, []

    def launch(process, *args, **kwargs):
        for workspace in jobs.iterdir():
            if not workspace.is_dir() or workspace.name == source or not (workspace / "order.json").is_file():
                continue
            stages = [json.loads(p.read_text()) for p in (workspace / "stages").glob("*.json")]
            if not armed and any(s["component"] == "LSTMBlackbox" and s["status"] == "running" for s in stages):
                config = "load-close-fault.json" if phase == "loader_close" else "index-read-fault.json"
                with (tmp_path / config).open("x") as stream:
                    json.dump(dict(target=str(payload), protect=protect, phase=phase,
                                   index=str(jobs / "checkpoint_index.sqlite3")), stream)
                armed.append(workspace)
                with monkeypatch.context() as environment:
                    variable, site = (("DSNNML_TEST_LOAD_CLOSE_ROOT", "checkpoint_load_close_site") if phase == "loader_close"
                                      else ("DSNNML_TEST_INDEX_READ_ROOT", "checkpoint_index_read_site"))
                    environment.setenv(variable, str(tmp_path))
                    environment.setenv("PYTHONPATH", str(Path(__file__).parent / site)
                                       + os.pathsep + os.environ.get("PYTHONPATH", ""))
                    return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(BaseProcess, "start", launch)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = (api.post("/production-orders", json=request) if global_lookup
                        else api.post(f"/jobs/{source}/retry", json={}))
            assert accepted.status_code == 202, accepted.text
            target = accepted.json()["job_id"]
            done = terminal(api, target)
            assert armed == [jobs / target], done
            if phase == "loader_close":
                observed = json.loads((tmp_path / "load-close-observed.json").read_text())
                assert observed["file"] == str(payload) and observed["read_calls"] > 0 and observed["stream_closed"]
                assert not (tmp_path / "protected-file-opens.jsonl").exists()
            else:
                observed = json.loads((tmp_path / "index-read-observed.json").read_text())
                assert observed["source"] == source
                audit = tmp_path / "protected-index-writes.jsonl"
                assert not audit.exists(), audit.read_text() if audit.exists() else ""
            assert observed["protected"] is protect
            if protect:
                assert done["status"] == "failed" and "维护任务卷" in done["error"], done
                assert not [e for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
                assert not list((jobs / target / "checkpoints/in_progress").glob("*.pt"))
                assert api.get(f"/jobs/{target}/model").status_code != 200
            else:
                assert done["status"] == "succeeded", done
                expected_epoch = 1 if phase == "loader_close" else 0
                assert done["summary"]["resumed_from_epoch"] == expected_epoch, done
                assert (done["summary"].get("resume_source_job_id") or "") == (source if expected_epoch else ""), done
                assert api.get(f"/jobs/{target}/card").status_code == 200
                assert api.get(f"/jobs/{target}/model").status_code == 200
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())
