"""Modal S3 continuation through real supervised processes and HTTP APIs."""

import hashlib
import json
import os
import sqlite3
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from functools import partial
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner
from tests.service.test_s3_modal import approved_modal
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_retry import _registry


def files(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def remove_stop(jobs, job):
    """Remove, never fabricate, authority in this test's fresh database."""
    with closing(sqlite3.connect(jobs / "control_plane.sqlite3")) as connection, connection:
        run = json.loads(connection.execute("SELECT status_json FROM training_runs WHERE job_id=?", (job,)).fetchone()[0])
        run.pop("ordinary_launch_authority", None)
        connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (json.dumps(run), job))


def delivery_runner(context, *, window=None, forbid_updates=False):
    """Fault only the real worker's final filesystem replace, never its trainer."""
    import torch

    replace, step = os.replace, torch.optim.AdamW.step

    def replacement(source, destination, *args, **kwargs):
        target = Path(destination)
        if ((window == "onnx" and target.name == "blackbox_step.onnx")
                or (window == "card" and target == context.runtime.workspace_path("card.json"))
                or (window == "resume" and target.name.endswith("-resume.json"))):
            raise OSError("synthetic modal delivery replace failure: " + window)
        return replace(source, destination, *args, **kwargs)

    def no_update(*args, **kwargs):
        raise AssertionError("completed modal recovery attempted an optimizer update")

    os.replace = replacement
    if forbid_updates:
        torch.optim.AdamW.step = no_update
    try:
        return build_production_node_runner(context.component).run(context)
    finally:
        os.replace, torch.optim.AdamW.step = replace, step


def delivery_registry(component, *, window=None, forbid_updates=False):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(delivery_runner, window=window, forbid_updates=forbid_updates)))
    return registry


def failed_epoch(jobs, inputs, request, *, epoch, source=None):
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(partial(_registry, epoch=epoch)))
    with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs,
            runner=DefaultJobRunner(execution_backends=backends))) as api:
        accepted = (api.post("/production-orders", json=request) if source is None else
                    api.post(f"/jobs/{source}/retry", json={"idempotency_key": f"failed-epoch-{epoch}"}))
        assert accepted.status_code == 202, accepted.text
        job = accepted.json()["job_id"]
        result = terminal(api, job)
        assert result["status"] == "failed", result
        pointer = next((jobs / job / "modal/in_progress").glob("*-resume.json"))
        assert json.loads(pointer.read_text("utf-8"))["completed_epoch"] == epoch
        assert [e["epoch"] for e in api.get(f"/jobs/{job}/events").json() if e["event"] == "epoch"] == [epoch]
    return job


@pytest.mark.parametrize("fault", ["valid", "ancestor-stop", "direct-pointer", "permission"])
def test_modal_three_generations_continue_without_replaying_epochs(tmp_path, fault):
    with approved_modal(tmp_path) as (request, _, inputs, fixture):
        request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 3
        jobs = tmp_path / "jobs"
        root = failed_epoch(jobs, inputs, request, epoch=1)
        original = files(jobs / root)
        middle = failed_epoch(jobs, inputs, request, epoch=2, source=root)
        if fault == "ancestor-stop":
            remove_stop(jobs, root)
        elif fault == "direct-pointer":
            next((jobs / middle / "modal/in_progress").glob("*-resume.json")).unlink()
        elif fault == "permission":
            fixture.deny_prefix = "data/"
        preserved = files(jobs / middle)
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            body = {"idempotency_key": "modal-third-generation"}
            preview = api.post(f"/jobs/{middle}/retry/validate", json=body)
            assert preview.status_code == 200, preview.text
            response = api.post(f"/jobs/{middle}/retry", json=body)
            if fault in {"ancestor-stop", "permission"}:
                assert not preview.json()["eligible"]
                assert response.status_code in (409, 422), response.text
                assert len(api.get("/jobs").json()["jobs"]) == 2
                assert files(jobs / root) == original and files(jobs / middle) == preserved
                return
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = terminal(api, target)
            if fault == "direct-pointer":
                assert result["status"] == "failed" and "required resume rejected" in result["error"], result
                assert not [e for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
                assert api.get(f"/jobs/{target}/model").status_code != 200
                assert files(jobs / root) == original and files(jobs / middle) == preserved
                return
            assert result["status"] == "succeeded", result
            assert result["root_job_id"] == root and result["source_job_id"] == middle and result["attempt"] == 3
            assert result["summary"]["resumed_from_epoch"] == 2
            assert result["summary"]["resume_source_job_id"] == middle
            assert [e["epoch"] for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"] == [3]
            assert api.get(f"/jobs/{target}/model").status_code == 200
            assert api.post(f"/jobs/{middle}/retry", json=body).json()["job_id"] == target
            order = api.get(f"/production-orders/{result['order_id']}").json()
            assert len(order["jobs"]) == 3
            assert order["order"]["s3_input_binding"]["source"] == request["data_bindings"]["modal.training_data"]
        assert files(jobs / root) == original and files(jobs / middle) == preserved


@pytest.mark.parametrize("completion", ["max_epochs", "early_stop", "unmarked_epoch"])
def test_modal_repeated_delivery_failures_keep_direct_recovery_without_updates(tmp_path, completion):
    with approved_modal(tmp_path) as (request, _, inputs, _):
        completed = 1
        if completion == "early_stop":
            request["recipe_snapshot"]["nodes"][0]["parameters"].update(
                epochs=3, early_stopping_patience=1, early_stopping_min_delta=1e6)
            completed = 2  # First epoch selects; the second exhausts patience.
        jobs, source = tmp_path / "jobs", None
        ancestors = {}
        for window in ("onnx", "card", None):
            backends = NodeExecutionBackendRegistry()
            backends.register(NodeProcessExecutionBackend(partial(
                delivery_registry, window=window, forbid_updates=source is not None)))
            with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs,
                    runner=DefaultJobRunner(execution_backends=backends))) as api:
                response = (api.post("/production-orders", json=request) if source is None else
                            api.post(f"/jobs/{source}/retry", json={"idempotency_key": "delivery-" + str(window)}))
                assert response.status_code == 202, response.text
                target = response.json()["job_id"]
                result = terminal(api, target)
                events = [e for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
                if source is not None:
                    assert events == [], "delivery-only recovery must not update the optimizer"
                if window is not None:
                    assert result["status"] == "failed" and "synthetic modal delivery replace failure" in result["error"], result
                    pointer = next((jobs / target / "modal/in_progress").glob("*-resume.json"), None)
                    assert pointer is not None, "failed delivery lost its own completed resume state"
                    assert json.loads(pointer.read_text("utf-8"))["completed_epoch"] == completed
                else:
                    assert result["status"] == "succeeded", result
                    assert result["summary"]["resumed_from_epoch"] == completed
                    assert result["summary"]["resume_source_job_id"] == source
                    assert api.get(f"/jobs/{target}/model").status_code == 200
                    assert result["attempt"] == 3 and result["root_job_id"] == next(iter(ancestors))
            assert all(files(jobs / job) == before for job, before in ancestors.items())
            if window is not None:
                if window == "onnx" and completion == "unmarked_epoch":
                    from dsnnml.training.resume_checkpoint import RunCheckpointStore

                    # Emulate the previously written, valid epoch-only format;
                    # absence of the new marker must not fabricate early stop.
                    pointer = next((jobs / target / "modal/in_progress").glob("*-resume.json"))
                    manifest = json.loads(pointer.read_text("utf-8"))
                    store = RunCheckpointStore(pointer.parent, component=manifest["component"],
                        node_id=manifest["node_id"], execution_fingerprint=manifest["execution_fingerprint"], run_id=target)
                    payload, status = store.load(pointer.parent)
                    assert status == "restored" and payload["stopped_early"] is False
                    payload.pop("epoch_completion_contract")
                    payload.pop("stopped_early")
                    store.save(payload, completed_epoch=1)
                ancestors[target] = files(jobs / target)
            source = target


@pytest.mark.parametrize("fault", ["permission", "payload", "stop-proof"])
def test_modal_queued_retry_rechecks_s3_and_stop_before_execution(tmp_path, monkeypatch, fault):
    with approved_modal(tmp_path) as (request, _, inputs, fixture):
        request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 2
        jobs = tmp_path / "jobs"
        source = failed_epoch(jobs, inputs, request, epoch=1)
        before, pending = files(jobs / source), []

        def hold(executor, fn, *args, **kwargs):
            future = Future()
            pending.append((fn, args, kwargs, future))
            return future

        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            # Pause only scheduling at the standard executor boundary; the
            # submitted service callback and actual recovery stay unmodified.
            with monkeypatch.context() as patch:
                patch.setattr(ThreadPoolExecutor, "submit", hold)
                response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "queued-modal"})
                assert response.status_code == 202, response.text
                target = response.json()["job_id"]
                assert api.get(f"/jobs/{target}").json()["status"] == "pending"
                if fault == "permission":
                    fixture.deny_prefix = "data/"
                elif fault == "payload":
                    next((tmp_path / "cache").rglob("payload.npz")).write_bytes(b"changed while queued")
                else:
                    remove_stop(jobs, source)
            assert len(pending) == 1
            fn, args, kwargs, future = pending[0]
            future.set_result(fn(*args, **kwargs))
            result = terminal(api, target)
            assert result["status"] == "failed", result
            assert not (jobs / target / "modal").exists()
            assert not [e for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
            assert api.get(f"/jobs/{target}/model").status_code != 200
        assert files(jobs / source) == before


def test_modal_completed_resume_write_failure_blocks_export_and_keeps_partial_files(tmp_path):
    with approved_modal(tmp_path) as (request, _, inputs, _):
        jobs, source, before = tmp_path / "jobs", None, None
        for window in ("onnx", "resume"):
            backends = NodeExecutionBackendRegistry()
            backends.register(NodeProcessExecutionBackend(partial(
                delivery_registry, window=window, forbid_updates=source is not None)))
            with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs,
                    runner=DefaultJobRunner(execution_backends=backends))) as api:
                response = (api.post("/production-orders", json=request) if source is None else
                            api.post(f"/jobs/{source}/retry", json={"idempotency_key": "resume-write-failure"}))
                assert response.status_code == 202, response.text
                target = response.json()["job_id"]
                result = terminal(api, target)
                assert result["status"] == "failed" and "synthetic modal delivery replace failure" in result["error"], result
                if source is not None:
                    assert not (jobs / target / "modal/modal.pt").exists()
                    assert list((jobs / target / "modal/in_progress").glob("*.pt")), "retain partial checkpoint bytes"
                    assert not list((jobs / target / "modal/in_progress").glob("*-resume.json"))
                    assert not [e for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
                    assert files(jobs / source) == before
                else:
                    source = target
            before = files(jobs / source)
        partial_files = files(jobs / target)
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            response = api.post(f"/jobs/{target}/retry", json={"idempotency_key": "do-not-borrow-root"})
            assert response.status_code == 202, response.text
            failed = terminal(api, response.json()["job_id"])
            assert failed["status"] == "failed" and "required resume rejected" in failed["error"], failed
            assert files(jobs / target) == partial_files and files(jobs / source) == before


@pytest.mark.parametrize("fault", ["stripped", "marker", "missing-marker", "bool", "stopping", "history"])
def test_modal_stripped_terminal_declaration_cannot_resume_training(tmp_path, fault):
    from dsnnml.training.resume_checkpoint import RunCheckpointStore

    with approved_modal(tmp_path) as (request, _, inputs, _):
        request["recipe_snapshot"]["nodes"][0]["parameters"].update(
            epochs=3, early_stopping_patience=1, early_stopping_min_delta=1e6)
        jobs = tmp_path / "jobs"
        backends = NodeExecutionBackendRegistry()
        backends.register(NodeProcessExecutionBackend(partial(delivery_registry, window="onnx")))
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs,
                runner=DefaultJobRunner(execution_backends=backends))) as api:
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            result = terminal(api, source)
            assert result["status"] == "failed" and "synthetic modal delivery replace failure" in result["error"]
        pointer = next((jobs / source / "modal/in_progress").glob("*-resume.json"))
        manifest = json.loads(pointer.read_text("utf-8"))
        store = RunCheckpointStore(pointer.parent, component=manifest["component"], node_id=manifest["node_id"],
                                   execution_fingerprint=manifest["execution_fingerprint"], run_id=source)
        payload, status = store.load(pointer.parent)
        assert status == "restored" and payload["completed_epoch"] == 2 and payload["stopped_early"] is True
        if fault == "stripped":
            payload.pop("epoch_completion_contract")
            payload.pop("stopped_early")
            payload["patience_left"] = 1
        elif fault == "marker":
            payload["epoch_completion_contract"] = "untrusted-terminal-state"
        elif fault == "missing-marker":
            payload.pop("epoch_completion_contract")
        elif fault == "bool":
            payload["stopped_early"] = 1
        elif fault == "stopping":
            payload["stopped_early"] = False
        else:
            payload["history"][-1]["val_loss"] = payload["history"][0]["val_loss"] - 1e7
        store.save(payload, completed_epoch=2)  # Re-sign only this synthetic source.
        preserved = files(jobs / source)
        backends = NodeExecutionBackendRegistry()
        backends.register(NodeProcessExecutionBackend(partial(delivery_registry, forbid_updates=True)))
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs,
                runner=DefaultJobRunner(execution_backends=backends))) as api:
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "reject-false-terminal"})
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = terminal(api, target)
            assert result["status"] == "failed" and "required resume rejected" in result["error"], result
            assert not [e for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
            assert api.get(f"/jobs/{target}/model").status_code != 200
        assert files(jobs / source) == preserved
