"""Actual staged candidate retries refuse newly protected direct-source progress."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_temporal_candidate_api import artifact, parent_job


@pytest.fixture
def failed_candidate(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    start, failed = BaseProcess.start, []
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent = parent_job(api, tmp_path)
        parent_bytes = _digests(jobs / parent)

        def start_process(process, *args, **kwargs):
            roots = [p for p in jobs.iterdir() if p.is_dir() and p.name != parent
                     and any(s["component"] == "LSTMBlackbox" and s["status"] == "running"
                             for s in _stages(p))]
            if roots and not failed:
                root, = roots
                failed.append(root)
                with monkeypatch.context() as environment:
                    environment.setenv("DSNNML_TEST_TEMPORAL_PROGRESS_ROOT", str(root))
                    environment.setenv("PYTHONPATH", str(Path(__file__).parent / "temporal_progress_site")
                                       + os.pathsep + os.environ.get("PYTHONPATH", ""))
                    return start(process, *args, **kwargs)
            return start(process, *args, **kwargs)

        with monkeypatch.context() as boundary:
            boundary.setattr(BaseProcess, "start", start_process)
            accepted = api.post(f"/jobs/{parent}/candidates", json=dict(
                artifact=artifact(tmp_path, "new", .2), epochs=1, batch_size=7,
                device="cpu", reason="synthetic native publication failure"))
            assert accepted.status_code == 202, accepted.text
            source = accepted.json()["job_id"]
            done = wait_for_job(api, source)
        assert failed == [jobs / source], done
        assert done["status"] == "failed" and "synthetic native publication storage failure" in done["error"], done
        assert len([e for e in api.get(f"/jobs/{source}/events").json() if e["event"] == "epoch"]) == 1
        preview = api.post(f"/jobs/{source}/retry/validate", json={})
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        source_bytes = _digests(jobs / source)
        yield api, jobs, parent, source
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest
                   for p, digest in {**parent_bytes, **source_bytes}.items())


def _stages(root):
    return [json.loads(p.read_text()) for p in (root / "stages").glob("*.json")]


def _digests(root):
    return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def test_temporal_retry_worker_refuses_progress_protected_after_admission(failed_candidate, tmp_path, monkeypatch):
    _refuses_progress(failed_candidate, tmp_path, monkeypatch)


@pytest.mark.parametrize("closed", ["manifest", "payload"])
def test_temporal_retry_worker_refuses_progress_protected_after_read(failed_candidate, tmp_path, monkeypatch, closed):
    _refuses_progress(failed_candidate, tmp_path, monkeypatch, closed=closed)


def test_temporal_retry_native_publication_failure_restores_without_training(failed_candidate):
    api, jobs, _, source = failed_candidate
    accepted = api.post(f"/jobs/{source}/retry", json={})
    assert accepted.status_code == 202, accepted.text
    retry = accepted.json()["job_id"]
    done = wait_for_job(api, retry)
    assert done["status"] == "succeeded", done
    card = api.get(f"/jobs/{retry}/card").json()
    assert card["training"]["resumed_from_epoch"] == 1, card
    assert not [e for e in api.get(f"/jobs/{retry}/events").json() if e["event"] == "epoch"]
    assert api.get(f"/jobs/{retry}/model").status_code == 200
    assert any((jobs / source / "checkpoints/in_progress").glob("*.pt"))


def _refuses_progress(failed_candidate, tmp_path, monkeypatch, *, closed=None):
    api, jobs, parent, source = failed_candidate
    progress = jobs / source / "checkpoints/in_progress"
    payload, = progress.glob("*.pt")
    manifest, = progress.glob("*-resume.json")
    trigger = manifest if closed == "manifest" else payload
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        running = [p for p in jobs.iterdir() if p.is_dir() and p.name not in {parent, source}
                   and any(s["component"] == "LSTMBlackbox" and s["status"] == "running" for s in _stages(p))]
        if running and not armed:
            if closed:
                with (tmp_path / "temporal-read-fault.json").open("x") as stream:
                    json.dump(dict(trigger=str(trigger), protected=str(payload)), stream)
            else:
                with (tmp_path / "candidate-read-fault.json").open("x") as stream:
                    json.dump(dict(mode="audit_read", jobs=str(jobs), target=str(progress),
                                   parent=source, trigger=str(payload)), stream)
                with (progress / ".maintainer-store.json").open("x") as stream:
                    stream.write('{"contract":"unverifiable-synthetic-storage"}')
            armed.append(running[0])
            with monkeypatch.context() as environment:
                environment.setenv("DSNNML_TEST_TEMPORAL_READ_ROOT" if closed else "DSNNML_TEST_CANDIDATE_READ_ROOT",
                                   str(tmp_path))
                environment.setenv("PYTHONPATH", str(Path(__file__).parent / ("temporal_read_site" if closed else "candidate_read_site"))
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
    if closed:
        assert json.loads((tmp_path / "temporal-read-observed.json").read_text()) == {
            "trigger": str(trigger), "protected": str(payload)}
    audit = tmp_path / "protected-file-opens.jsonl"
    assert not audit.exists(), audit.read_text() if audit.exists() else ""
    assert done["status"] == "failed", done
    assert not [e for e in api.get(f"/jobs/{retry}/events").json() if e["event"] == "epoch"]
    assert api.get(f"/jobs/{retry}/model").status_code != 200
    assert any(progress.glob("*-resume.json")) and payload.is_file()
