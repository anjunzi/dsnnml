"""Explicit installed-runtime S3 rejection acceptance, never pytest collection.

Only newly created synthetic tasks are faulted. Original checkpoint bytes and
the pre-fault database are retained outside the task directory. Results are
observed through production HTTP/retry, not fabricated recovery authority.
"""

import json
import sqlite3
from contextlib import closing
from copy import deepcopy
from functools import partial

import onnx  # noqa: F401 -- qualified native import order
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.runner import DefaultJobRunner
from scripts.s3_production_acceptance import sample_component, training_parameters
from tests.service.minio_recovery_acceptance import files
from tests.service.s3_recovery_support import epoch_exit_registry, terminal
from tests.service.s3_socket_acceptance import socket_api


def verify_strict_rejections(config, request, output, *, credentials, config_path):
    if sample_component(request) != "LSTMBlackbox":
        raise ValueError("bounded LSTM-only strict retry acceptance")
    output.mkdir()  # Existing task/evidence directories are never accepted.
    report = dict(status="failed", cases=[], production_approved=False,
                  transport="root_TestClient_retry_real_loopback_serve")
    try:
        for fault in ("checkpoint-missing", "checkpoint-damaged", "stop-proof", "ancestor-stop-proof"):
            case = output / fault
            case.mkdir()
            jobs = case / "jobs"
            body = deepcopy(request)
            body["initialization_policy"] = "fresh"
            body["device"] = "cpu"
            body["idempotency_key"] = "strict-denial-" + fault
            generations = 2 if fault == "ancestor-stop-proof" else 1
            training_parameters(body)["epochs"] = generations + 1
            ancestors = []
            original_files = {}
            for epoch in range(1, generations + 1):
                backend = NodeExecutionBackendRegistry()
                backend.register(NodeProcessExecutionBackend(partial(epoch_exit_registry, epoch=epoch)))
                with config.open_inputs(**credentials) as inputs, TestClient(create_app(
                    jobs_dir=jobs, s3_inputs=inputs, runner=DefaultJobRunner(execution_backends=backend)
                )) as api:
                    response = (api.post("/production-orders", json=body) if not ancestors else
                                api.post(f"/jobs/{ancestors[-1]}/retry", json={"idempotency_key": "recorded-generation-2"}))
                    assert response.status_code == 202, "synthetic source refused"
                    source = response.json()["job_id"]
                    failed = terminal(api, source)
                    assert failed["status"] == "failed" and failed["attempt"] == epoch
                    assert [event["epoch"] for event in api.get(f"/jobs/{source}/events").json()
                            if event["event"] == "epoch"] == [epoch]
                    ancestors.append(source)
                    assert failed["root_job_id"] == ancestors[0]
                original_files[source] = files(jobs / source)
            # Back up the actual closed synthetic DB before removing evidence.
            with closing(sqlite3.connect(jobs / "control_plane.sqlite3")) as connection, closing(
                    sqlite3.connect(case / "before-fault.sqlite3")) as retained:
                connection.backup(retained)
            if fault.startswith("checkpoint-"):
                pointer = next((jobs / source / "checkpoints/in_progress").glob("*-resume.json"))
                metadata = json.loads(pointer.read_text("utf-8"))
                checkpoint = pointer.parent / metadata["checkpoint_file"]
                assert checkpoint.is_file() and metadata["completed_epoch"] == 1
                checkpoint.rename(case / "original-checkpoint.retained")
                if fault == "checkpoint-damaged":
                    checkpoint.write_bytes(b"owned synthetic damaged checkpoint")
            else:
                victim = ancestors[0] if fault == "ancestor-stop-proof" else source
                with closing(sqlite3.connect(jobs / "control_plane.sqlite3")) as connection, connection:
                    row = connection.execute("SELECT status_json FROM training_runs WHERE job_id=?", (victim,)).fetchone()
                    state = json.loads(row[0])
                    assert state.pop("ordinary_launch_authority", None), "original trusted authority absent"
                    connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (json.dumps(state), victim))
            retained_sources = {ancestor: files(jobs / ancestor) for ancestor in ancestors}
            cache = files(config.cache_root)
            observation = dict(fault=fault, source_job_id=source, ancestors=ancestors,
                               original_source_files=original_files, after_fault_source_files=retained_sources,
                               source_epochs=generations, retry_epochs=0, status="failed")
            report["cases"].append(observation)
            try:
                with socket_api(config_path, config.sha256, jobs, case / "serve.log",
                                credentials=credentials, source_job_id=source) as api:
                    retry_body = {"idempotency_key": "must-not-train"}
                    response = api.post(f"/jobs/{source}/retry", json=retry_body)
                    observation["retry_http_status"] = response.status_code
                    if fault.startswith("checkpoint-"):
                        assert response.status_code == 202, "expected asynchronous strict checkpoint validation"
                        child = response.json()["job_id"]
                        result = terminal(api, child)
                        assert result["status"] == "failed" and "required resume rejected" in result["error"]
                        assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
                        assert not (jobs / child / "onnx").exists()
                        assert api.post(f"/jobs/{source}/retry", json=retry_body).json()["job_id"] == child
                        observation.update(retry_job_id=child, rejection=result["error"])
                        expected_jobs = len(ancestors) + 1
                    else:
                        assert response.status_code in (409, 422), "missing stop authority admitted"
                        expected_jobs = len(ancestors)
                    assert len(api.get("/jobs").json()["jobs"]) == expected_jobs
                    assert len(api.get("/production-orders").json()["orders"]) == 1
                observation["status"] = "passed"
            finally:
                assert files(config.cache_root) == cache, "retry mutated cached original input"
                assert {ancestor: files(jobs / ancestor) for ancestor in ancestors} == retained_sources
        report["status"] = "passed"
    finally:
        with (output / "acceptance.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
    return report
