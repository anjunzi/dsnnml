"""Public CPU order/Run/download and recovery gates for frozen CNN -> LSTM."""

import copy
import json
import os
import threading

import numpy as np
import onnxruntime as ort
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.cnn_temporal_source_validation import _validate
from dsnnml.service.runner import DefaultJobRunner, NodeRunnerRegistry, build_production_node_runner
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_graph import recipe
from tests.service.test_cnn_temporal_source import body, files
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_cnn_temporal_training import OPTIONS


@pytest.fixture
def request_body(trained_source, tmp_path):
    request = body(tmp_path)
    report = _validate({"parent": str(trained_source), "body": request})
    assert report["valid"], report
    graph = recipe(trained_source.name, report["report"]["source"]["source_identity"], request["parameters"])
    graph["nodes"][1]["parameters"] = copy.deepcopy(OPTIONS)
    return {"name": "CNN temporal CPU acceptance", "recipe_snapshot": graph,
            "data_bindings": {"cnn.training_data": request["artifact"]}, "device": "cpu",
            "requested_delivery_format": "onnx",
            "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False}}


def inline_runner():
    registry = NodeRunnerRegistry()
    for name in ("CNNFieldEncoder", "LSTMBlackbox"):
        registry.register(build_production_node_runner(name))
    return DefaultJobRunner(node_runners=registry)


@pytest.mark.parametrize("window", ["exists", "open"])
def test_pinned_features_disappearing_during_read_are_not_rebuilt(
        trained_source, request_body, monkeypatch, window):
    """A lost published feature file must fail the public Run, not regenerate it."""
    from pathlib import Path

    request_body["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = 1
    before = files(trained_source)
    exists = Path.exists
    open_file = Path.open
    removed = []
    armed = []

    def hold_feature(path):
        held = path.with_name("test-held-features.npz")
        path.rename(held)
        removed.append((path, held, held.read_bytes()))

    def disappear_on_existing_feature_check(path):
        present = exists(path)
        if (not removed and present and path.name == "cnn_temporal_features.npz"
                and path.parent.parent == trained_source.parent):
            if window == "exists":
                hold_feature(path)
                return False
            armed.append(path)
        return present

    def disappear_on_open(path, *args, **kwargs):
        if window == "open" and not removed and path in armed:
            hold_feature(path)
        return open_file(path, *args, **kwargs)

    with TestClient(create_app(jobs_dir=trained_source.parent, runner=inline_runner())) as client:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "exists", disappear_on_existing_feature_check)
            patch.setattr(Path, "open", disappear_on_open)
            response = client.post("/production-orders", json=request_body)
            assert response.status_code == 202, response.text
            job = response.json()["job_id"]
            result = _wait(client, job)
        assert len(removed) == 1, "filesystem failure window was not exercised"
        path, held, original = removed[0]
        assert not path.exists(), "lost pinned feature artifact was silently rebuilt"
        assert held.read_bytes() == original
        assert result["status"] == "failed", result
        assert client.get(f"/jobs/{job}/model").status_code == 409
        assert not [event for event in client.get(f"/jobs/{job}/events").json()
                    if event["event"] == "epoch"]
    assert files(trained_source) == before


def test_public_order_real_workers_card_model_and_idempotency(trained_source, request_body):
    before = files(trained_source)
    request_body["idempotency_key"] = "cnn-temporal-" + request_body["data_bindings"]["cnn.training_data"]["checksum"][-12:]
    # Use a per-test artifact URI to keep module-shared order keys distinct.
    request_body["idempotency_key"] += str(abs(hash(request_body["data_bindings"]["cnn.training_data"]["uri"])))
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        preview = client.post("/model-graphs/validate", json={"graph": request_body["recipe_snapshot"]})
        assert preview.status_code == 200 and preview.json()["production_ready"], preview.text
        reply = client.post("/production-orders", json=request_body)
        assert reply.status_code == 202, reply.text
        job = reply.json()["job_id"]
        assert client.post("/production-orders", json=request_body).json()["job_id"] == job
        info = _wait(client, job)
        assert info["status"] == "succeeded", info
        card = client.get(f"/jobs/{job}/card")
        model = client.get(f"/jobs/{job}/model")
        assert card.status_code == model.status_code == 200
        assert card.json()["model_contract"]["execution_shape"] == "cnn_temporal_v1"
        assert "acceptance" in card.json()
        inspected = client.post(f"/jobs/{job}/cnn-temporal-artifacts/validate")
        assert inspected.status_code == 200, inspected.text
        assert inspected.json()["status"] == "files_verified", inspected.text
        assert not inspected.json()["cleanup_allowed"]
        events = client.get(f"/jobs/{job}/events").json()
        epochs = [event for event in events if event["event"] == "epoch"]
        assert [event["epoch"] for event in epochs] == [1, 2, 3]
        assert all(event["node_id"] == "lstm" and event["component"] == "LSTMBlackbox" for event in epochs)
        assert [(event["train_loss"], event["val_loss"]) for event in epochs] == [
            (record["train_loss"], record["val_loss"]) for record in card.json()["training"]["history"]]
        assert model.content == (trained_source.parent / job / "onnx/blackbox_step.onnx").read_bytes()
        # Execute the actual HTTP download, not a path to an internal export.
        parameters = request_body["recipe_snapshot"]["metadata"]["cnn_temporal_data"]
        dimension = parameters.get("spatial_dimension", 2)
        axes = {1: ("grid_length",), 2: ("grid_height", "grid_width"),
                3: ("grid_depth", "grid_height", "grid_width")}[dimension]
        width = parameters["sequence_length"] * len(parameters["input_variables"])
        for axis in axes:
            width *= parameters[axis]
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = ort.InferenceSession(model.content, sess_options=options, providers=["CPUExecutionProvider"])
        assert session.get_inputs()[0].shape[1] == width
        assert card.json()["extra"]["input"]["flatten_order"] == "time_then_" + {1: "NCL_C_order", 2: "NCHW_C_order", 3: "NCDHW_C_order"}[dimension]
        for batch in (1, 2):
            prediction = session.run(None, {"grid_history": np.zeros((batch, width), dtype=np.float32)})[0]
            assert prediction.shape == (batch, len(parameters["target_variables"]))
            assert np.isfinite(prediction).all()
        assert client.post(f"/jobs/{job}/retry", json={}).status_code == 409
    assert files(trained_source) == before


@pytest.mark.parametrize("fault", ["invalid_initialization", "fmu", "default_options", "binding", "bool_trainable", "extra_node", "cuda", "hpo"])
def test_bad_public_request_does_not_queue(trained_source, request_body, fault):
    if fault == "invalid_initialization":
        # Valid fresh/retrain and recovery are exercised in test_cnn_temporal_retraining.
        request_body["initialization_policy"] = "unknown_policy"
    elif fault == "fmu":
        request_body["requested_delivery_format"] = "fmu"
    elif fault == "default_options":
        request_body.pop("delivery_options")
    elif fault == "binding":
        request_body["data_bindings"] = {}
    elif fault == "bool_trainable":
        request_body["recipe_snapshot"]["nodes"][0]["trainable"] = 0
    elif fault == "cuda":
        request_body["device"] = "cuda:9999"
    elif fault == "hpo":
        request_body["recipe_snapshot"]["nodes"][1]["parameters"]["hpo"] = {}
    else:
        request_body["recipe_snapshot"]["nodes"].append(copy.deepcopy(request_body["recipe_snapshot"]["nodes"][0]))
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        before = client.get("/jobs").json()
        response = client.post("/production-orders", json=request_body)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json() == before


@pytest.mark.parametrize("fault", ["root_card", "early", "corrupt_checkpoint", "run_commit", "acceptance_card"])
def test_failed_run_download_gate_and_strict_retry(trained_source, request_body, monkeypatch, fault):
    import dsnnml.service.cnn_temporal_job as module
    request_body["device"] = os.environ.get("DSNNML_TEST_CUDA", "cpu")
    app = create_app(jobs_dir=trained_source.parent, runner=inline_runner())
    with TestClient(app) as client:
        with monkeypatch.context() as patch:
            if fault == "early":
                patch.setattr(module, "run_cnn_temporal_graph", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("before checkpoint")))
            elif fault == "run_commit":
                from dsnnml.service.order_repository import ProductionOrderRepository
                upsert = ProductionOrderRepository.upsert_run
                fired = []
                def fail_commit(repository, info):
                    if info["status"] == "succeeded" and not fired:
                        fired.append(True)
                        raise OSError("Run commit failure")
                    return upsert(repository, info)
                patch.setattr(ProductionOrderRepository, "upsert_run", fail_commit)
            elif fault == "acceptance_card":
                import json
                from pathlib import Path
                write = Path.write_text
                def fail_acceptance(path, value, *args, **kwargs):
                    if path.name == "card.json" and "acceptance" in json.loads(value):
                        raise OSError("acceptance card failure")
                    return write(path, value, *args, **kwargs)
                patch.setattr(Path, "write_text", fail_acceptance)
            else:
                replace = module.os.replace
                def fail_card(src, dst):
                    if dst.name == "card.json":
                        raise OSError("card failure")
                    return replace(src, dst)
                patch.setattr(module.os, "replace", fail_card)
            reply = client.post("/production-orders", json=request_body)
            assert reply.status_code == 202, reply.text
            job = reply.json()["job_id"]
            assert _wait(client, job)["status"] == "failed"
        assert client.get(f"/jobs/{job}/model").status_code == 409
        assert client.get(f"/jobs/{job}/card").status_code == 409
        if fault == "corrupt_checkpoint":
            checkpoint = next((trained_source.parent / job / "cnn_temporal_training").glob("*.pt"))
            checkpoint.write_bytes(b"corrupt test-owned checkpoint")
        before = files(trained_source.parent / job)
        monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("completed recovery updated weights"))
        response = client.post(f"/jobs/{job}/retry", json={"idempotency_key": "retry-once"})
        if fault in {"early", "corrupt_checkpoint"}:
            assert response.status_code == 409, response.text
        else:
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            info = _wait(client, target)
            assert info["status"] == "succeeded", info
            assert client.get(f"/jobs/{target}/model").status_code == 200
            inspected = client.post(f"/jobs/{target}/cnn-temporal-artifacts/validate")
            assert inspected.status_code == 200 and inspected.json()["status"] == "files_verified", inspected.text
            events = client.get(f"/jobs/{target}/events").json()
            assert not [event for event in events if event["event"] == "epoch"]
            starts = [event for event in events if event["event"] == "run_start"]
            assert starts[-1]["resumed_from_epoch"] == 3
            assert starts[-1]["training_complete"] is True
            assert starts[-1]["resume_source_job_id"] == job
            assert client.post(f"/jobs/{job}/retry", json={"idempotency_key": "retry-once"}).json()["job_id"] == target
        assert files(trained_source.parent / job) == before


def test_cancel_after_training_never_exposes_registered_artifacts(trained_source, request_body, monkeypatch):
    import dsnnml.service.cnn_temporal_job as module
    ready, release = threading.Event(), threading.Event()
    finish = module.finalize_run_delivery
    def pause(ctx, *args):
        ready.set()
        if not release.wait(30):
            raise RuntimeError("test control timed out")
        return finish(ctx, *args)
    monkeypatch.setattr(module, "finalize_run_delivery", pause)
    with TestClient(create_app(jobs_dir=trained_source.parent, runner=inline_runner())) as client:
        reply = client.post("/production-orders", json=request_body)
        assert reply.status_code == 202, reply.text
        job = reply.json()["job_id"]
        try:
            assert ready.wait(30)
            assert client.get(f"/jobs/{job}/model").status_code == 409
            assert client.get(f"/jobs/{job}/card").status_code == 409
            canceled = client.post(f"/jobs/{job}/cancel", json={"reason": "CPU acceptance cancellation"})
            assert canceled.status_code in (200, 202), canceled.text
        finally:
            release.set()
        assert _wait(client, job)["status"] == "canceled"
        assert client.get(f"/jobs/{job}/model").status_code == 409
        assert client.post(f"/jobs/{job}/retry", json={}).status_code == 409
        assert list((trained_source.parent / job / "cnn_temporal_training").glob("*.pt"))


def test_training_success_is_not_acceptance_or_release_approval(trained_source, request_body):
    from tests.service.test_acceptance import rule
    request_body["acceptance_criteria"] = [rule(threshold=1.0)]
    with TestClient(create_app(jobs_dir=trained_source.parent, runner=inline_runner())) as client:
        response = client.post("/production-orders", json=request_body)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        info = _wait(client, job)
        assert info["status"] == "succeeded", info
        assert info["acceptance"]["status"] == "failed"
        assert not info["acceptance"]["publishable"]
        card = client.get(f"/jobs/{job}/card").json()
        assert not card["extra"]["release_approved"]
        assert card["acceptance"]["status"] == "failed"


def test_epoch_visible_over_http_before_training_finishes(trained_source, request_body, monkeypatch):
    from dsnnml.training.logger import TrainingLogger
    ready, release = threading.Event(), threading.Event()
    write = TrainingLogger.epoch
    def pause(log, record):
        write(log, record)
        if record["epoch"] == 1:
            ready.set()
            if not release.wait(30):
                raise RuntimeError("epoch visibility test timed out")
    monkeypatch.setattr(TrainingLogger, "epoch", pause)
    with TestClient(create_app(jobs_dir=trained_source.parent, runner=inline_runner())) as client:
        response = client.post("/production-orders", json=request_body)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        try:
            assert ready.wait(30)
            events = client.get(f"/jobs/{job}/events").json()
            assert [e["epoch"] for e in events if e["event"] == "epoch"] == [1]
            assert not any(e["event"] == "run_end" for e in events)
            assert client.get(f"/jobs/{job}").json()["status"] == "running"
            assert client.get(f"/jobs/{job}/model").status_code == 409
        finally:
            release.set()
        assert _wait(client, job)["status"] == "succeeded"
        stream = client.get(f"/jobs/{job}/logs")
        assert stream.status_code == 200
        events = [json.loads(line[6:]) for line in stream.text.splitlines() if line.startswith("data: ")]
        assert [e["epoch"] for e in events if e["event"] == "epoch"] == [1, 2, 3]
        assert events[-1] == {"event": "stream_end", "status": "succeeded"}
