"""Real stage consumers must refuse protected own-Run upstream artifacts."""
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


@pytest.mark.parametrize("consumer", ["LSTMBlackbox", "PODDecoder"])
def test_temporal_consumer_refuses_protected_upstream_before_read(tmp_path, monkeypatch, consumer):
    _refuses_reads(tmp_path, monkeypatch, consumer)


def test_temporal_decoder_refuses_parent_model_protected_after_upstream_read(tmp_path, monkeypatch):
    _refuses_reads(tmp_path, monkeypatch, "PODDecoder", late_parent=True)


def _refuses_reads(tmp_path, monkeypatch, consumer, *, late_parent=False):
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent = parent_job(api, tmp_path)
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (jobs / parent).rglob("*") if p.is_file()}
    new = artifact(tmp_path, "new", .2)
    start, armed = BaseProcess.start, []
    fixture = Path(__file__).parent / ("temporal_read_site" if late_parent else "candidate_read_site")
    protected = jobs / parent / "onnx/blackbox_step.onnx"
    observed = []

    def start_process(process, *args, **kwargs):
        records = [json.loads(p.read_text()) for folder in jobs.iterdir() if folder.is_dir() and folder.name != parent
                   for p in (folder / "stages").glob("*.json")]
        if not armed and any(s["component"] == consumer and s["status"] == "running" for s in records):
            producer = "PODReducer" if consumer == "LSTMBlackbox" else "LSTMBlackbox"
            previous, = [s for s in records if s["component"] == producer and s["status"] == "succeeded"]
            trigger = Path(previous["artifacts"]["checkpoint"])
            original[trigger] = hashlib.sha256(trigger.read_bytes()).hexdigest()
            if late_parent:
                with (tmp_path / "temporal-read-fault.json").open("x") as stream:
                    json.dump(dict(trigger=str(trigger), protected=str(protected)), stream)
                observed.append(dict(trigger=str(trigger), protected=str(protected)))
            else:
                with (tmp_path / "candidate-read-fault.json").open("x") as stream:
                    json.dump(dict(mode="audit_read", jobs=str(jobs), parent=parent,
                                   target=str(trigger.parent), trigger=str(trigger)), stream)
                with (trigger.parent / ".maintainer-store.json").open("x") as stream:
                    stream.write('{"contract":"unverifiable-synthetic-storage"}')
            armed.append(consumer)
            with monkeypatch.context() as environment:
                environment.setenv("DSNNML_TEST_TEMPORAL_READ_ROOT" if late_parent else "DSNNML_TEST_CANDIDATE_READ_ROOT",
                                   str(tmp_path))
                environment.setenv("PYTHONPATH", str(fixture) + os.pathsep + os.environ.get("PYTHONPATH", ""))
                return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(BaseProcess, "start", start_process)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            body = dict(artifact=new, epochs=1, batch_size=7, device="cpu", reason="protected own upstream")
            if late_parent:
                body["assessment"] = dict(retention_data=artifact(tmp_path, "retention", 0.),
                                          adaptation_data=artifact(tmp_path, "adaptation", .3))
            accepted = api.post(f"/jobs/{parent}/candidates", json=body)
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            done = wait_for_job(api, child)
            assert armed == [consumer], done
            if late_parent:
                assert [json.loads((tmp_path / "temporal-read-observed.json").read_text())] == observed
            audit = tmp_path / "protected-file-opens.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            assert done["status"] == "failed" and "维护任务卷" in done["error"], done
            assert len([e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]) == int(consumer == "PODDecoder")
            assert api.get(f"/jobs/{child}/model").status_code != 200
            stages = api.get(f"/jobs/{child}/stages").json()
            assert not [s for s in stages if s["component"] == consumer and s["status"] == "succeeded"]
    if consumer == "PODDecoder":
        assert any((jobs / child / "checkpoints/in_progress").glob("*-resume.json"))
        assert any((jobs / child / "checkpoints/in_progress").glob("*.pt"))
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())
