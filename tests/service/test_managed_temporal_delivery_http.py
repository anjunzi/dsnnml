"""Strict temporal delivery must stop at the first protected input."""
import json
import os
from contextlib import contextmanager
from multiprocessing.process import BaseProcess
from pathlib import Path

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_s3_temporal_inputs import approved_temporal


def test_delivery_stops_after_progress_digest_close(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    opener, protected, later_reads = Path.open, [], []

    @contextmanager
    def observe(path, stream):
        with stream:
            yield stream
        # Only the HTTP owner is instrumented; real training and export
        # workers are separate processes. Do not change any progress bytes.
        with opener(path.parent / ".maintainer-store.json", "x") as marker:
            marker.write('{"contract":"unverifiable-synthetic-storage"}')
        protected.append(path)

    def opened(path, mode="r", *args, **kwargs):
        if protected and "r" in mode and (path.parent.name == "stages" or path.parent.parent.name == "temporal"):
            later_reads.append(path)
        stream = opener(path, mode, *args, **kwargs)
        if (not protected and mode == "rb" and path.suffix == ".pt"
                and path.parent.name == "in_progress" and jobs in path.parents):
            return observe(path, stream)
        return stream

    with approved_temporal(tmp_path) as (body, _, inputs, fixture):
        objects = dict(fixture.objects)
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            with monkeypatch.context() as patch:
                patch.setattr(Path, "open", opened)
                response = api.post("/production-orders", json=body)
                assert response.status_code == 202, response.text
                job_id = response.json()["job_id"]
                done = wait_for_job(api, job_id)
            assert len(protected) == 1 and protected[0].is_file()
            assert not later_reads, later_reads
            assert done["status"] == "failed", done
            assert not (jobs / job_id / "onnx/blackbox_step.onnx").exists()
            assert fixture.objects == objects


def test_decoder_stops_after_final_progress_payload(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        for stage in jobs.glob("*/stages/*.json"):
            value = json.loads(stage.read_text())
            if value["component"] != "PODDecoder" or value["status"] != "running" or armed:
                continue
            root = stage.parent.parent
            progress, = (root / "checkpoints/in_progress").glob("*.pt")
            dataset, = (tmp_path / "cache").rglob("payload.npz")
            # The decoder validates the payload, then reloads it to bind
            # the delivered best weights to the completed training budget.
            settings = dict(trigger=str(progress), dataset=str(dataset), selected="payload",
                            occurrence=2, protect=True, audit_paths=[str(dataset)] + [
                                str(p) for p in (root / "temporal").rglob("*.pt")])
            (tmp_path / "projection-read-fault.json").write_text(json.dumps(settings))
            armed.append(progress)
            with monkeypatch.context() as env:
                env.setenv("DSNNML_TEST_TEMPORAL_PROJECTION_ROOT", str(tmp_path))
                env.setenv("PYTHONPATH", str(Path(__file__).parent / "temporal_projection_read_site")
                           + os.pathsep + os.environ.get("PYTHONPATH", ""))
                return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with approved_temporal(tmp_path) as (body, _, inputs, fixture):
        objects = dict(fixture.objects)
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            with monkeypatch.context() as patch:
                patch.setattr(BaseProcess, "start", start_process)
                response = api.post("/production-orders", json=body)
                assert response.status_code == 202, response.text
                job_id = response.json()["job_id"]
                done = wait_for_job(api, job_id)
            assert len(armed) == 1 and armed[0].is_file(), done
            assert json.loads((tmp_path / "projection-read-observed.json").read_text())["stream_closed"]
            audit = tmp_path / "projection-extra-opens.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            assert done["status"] == "failed", done
            assert not (jobs / job_id / "onnx/blackbox_step.onnx").exists()
            assert fixture.objects == objects
