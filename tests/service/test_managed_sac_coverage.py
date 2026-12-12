"""SAC coverage reads must honor maintenance without changing training."""
import hashlib
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_sac_simulation import wait
from tests.service.test_sac_step_api import body


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("protected", ["root", "stages", "onnx", "environment"])
def test_sac_coverage_refuses_protected_source_before_read(tmp_path, monkeypatch, family, protected):
    data = tmp_path / "data"
    data.mkdir()
    training, artifact = body(data, family)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        created = api.post("/production-orders", json=training)
        assert created.status_code == 202, created.text
        job_id = created.json()["job_id"]
        trained = wait(api, job_id)
        assert trained["status"] == "succeeded", trained
        request = dict(environment_sha256=artifact["checksum"][7:], member="train_initial_states",
            columns=[0], row_start=0, row_stop=2,
            parameters=dict(bounds=[[-1, 1]], input_names=["position"], input_units=["1"], n_bins=4))
        url = f"/coverage/sac-runs/{job_id}"
        baseline = api.post(url + "/evaluate", json=request)
        assert baseline.status_code == 200, baseline.text
        root = jobs / job_id
        directory = {"root": root, "stages": root / "stages", "onnx": root / "onnx",
                     "environment": data}[protected]
        original = {p: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in directory.rglob("*") if p.is_file()}
        with (directory / ".maintainer-store.json").open("x") as stream:
            stream.write('{"contract":"unverifiable-synthetic-storage"}')
        before = api.get("/jobs").json()
        original_open = Path.open
        original_popen = subprocess.Popen
        reads = []
        processes = []

        def observe(path, *args, **kwargs):
            mode = args[0] if args else kwargs.get("mode", "r")
            if "r" in mode and path in original:
                reads.append(str(path.relative_to(directory)))
            return original_open(path, *args, **kwargs)

        def launch(*args, **kwargs):
            processes.append(1)
            return original_popen(*args, **kwargs)

        with monkeypatch.context() as files:
            files.setattr(Path, "open", observe)
            files.setattr(subprocess, "Popen", launch)
            rejected = api.post(url + "/reports", json=request)
        assert rejected.status_code == 409, rejected.text
        assert rejected.json()["error"]["code"] == "COVERAGE_RUN_SOURCE_INVALID"
        assert reads == [], reads
        assert processes == []
        assert "report_id" not in rejected.json()
        assert api.get("/jobs").json() == before
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())
