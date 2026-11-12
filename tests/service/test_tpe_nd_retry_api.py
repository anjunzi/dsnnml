"""Continuous vs failed-epoch HTTP recovery for fixed custom ND architectures."""

import copy
import json
import os

import numpy as np
import onnxruntime as ort
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from scripts.generate_cnn_nd_samples import arrays, parameters
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_admission import prepared
from tests.service.test_tpe_supervision import _partial_tpe_failure


def _assert_checkpoint_state_equal(baseline, child, expected_trials,
                                    *, pattern="tpe/trial-*/checkpoints/in_progress/*resume.json"):
    fields = ("model_state_dict", "best_state_dict", "optimizer_state_dict", "torch_rng_state",
              "data_loader_generator_state", "cuda_rng_state", "history", "completed_epoch",
              "best_epoch", "best_val_loss", "input_mean", "input_scale", "output_mean", "output_scale")

    def compare(left, right):
        if isinstance(left, torch.Tensor):
            assert isinstance(right, torch.Tensor) and torch.equal(left, right)
        elif isinstance(left, dict):
            assert isinstance(right, dict) and left.keys() == right.keys()
            for key in left:
                compare(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            assert type(left) is type(right) and len(left) == len(right)
            for a, b in zip(left, right):
                compare(a, b)
        else:
            assert type(left) is type(right) and left == right

    manifests = list(baseline.glob(pattern))
    assert len(manifests) == expected_trials
    for manifest in manifests:
        other = child / manifest.relative_to(baseline)
        states = [torch.load(p.parent / json.loads(p.read_text())["checkpoint_file"],
                             map_location="cpu", weights_only=True) for p in (manifest, other)]
        # Run fingerprints intentionally differ; compare actual numerical state.
        for field in fields:
            compare(states[0][field], states[1][field])


def _fail_inside_third_candidate(context):
    from dsnnml.service.tpe_cnn_execution import execute_tpe_cnn_trials
    from dsnnml.service.tpe_order_contract import prepare_tpe_order

    order = json.loads((context.runtime.local_workspace() / "order.json").read_text(encoding="utf-8"))
    plan = prepare_tpe_order(order, context.runtime.local_workspace(), context.runtime.run_id)
    assert plan["context"].envelope.to_dict() == context.envelope.to_dict()

    class ThirdCandidateFailure:
        batches = 0

        def raise_if_requested(self, point):
            if context.cancellation_token is not None:
                context.cancellation_token.raise_if_requested(point)
            if point == "cnn_train_batch":
                self.batches += 1
                # Nine rows / batch four: six batches per two-epoch candidate.
                # Two candidates finish; the third has a complete epoch saved.
                if self.batches == 17:
                    raise RuntimeError("owned failure inside adaptive third candidate")

    plan["context"].cancellation_token = ThirdCandidateFailure()
    execute_tpe_cnn_trials(plan["context"], plan["spec"], timeout_seconds=plan["timeout_seconds"],
                          max_reserved_epochs=plan["max_reserved_epochs"])
    raise AssertionError("adaptive candidate failure was not reached")


@pytest.mark.skipif(os.name != "nt", reason="Real owned ND CPU recovery")
@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("phase", ["startup", "adaptive"])
def test_real_nd_http_recovery_matches_continuous(tmp_path, monkeypatch, dimension, phase):
    from dsnnml.service import tpe_root_dispatch

    order, _, _ = prepared(tmp_path)
    params = parameters(dimension)
    hpo = order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]
    hpo.update(timeout_seconds=300, search_space={"lr": [.001, .002]}, max_trials=2, startup_trials=2)
    if phase == "adaptive":
        hpo.update(search_space={"lr": [.0001 * i for i in range(1, 17)]}, max_trials=3, max_suggestions=64)
    params["hpo"] = hpo
    order["recipe_snapshot"]["nodes"][0]["parameters"] = params
    data = arrays(dimension)
    path = tmp_path / "nd.npz"
    np.savez_compressed(path, **data)
    order["data_bindings"]["cnn.training_data"] = ArtifactRef.from_local_file(
        "nd", path, kind="dataset", format="npz", metadata={"contract_id": "grid-supervised-v1",
        "input_variables": params["input_variables"], "output_variables": params["output_variables"]}).to_dict()
    app = create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
    with TestClient(app) as client:
        manager = app.state.manager

        def finish(response):
            assert response.status_code == 202, response.text
            run_id = response.json()["job_id"]
            with manager._lock:
                future = manager._futures[run_id]
            future.result(timeout=600)
            return run_id, manager._orders.get_run(run_id)

        baseline_id, baseline = finish(client.post("/cnn/tpe/orders", json={**order, "idempotency_key": "continuous"}))
        assert baseline["status"] == "succeeded"
        interrupted = copy.deepcopy(order)
        interrupted["order_id"] = "nd-interrupted"
        with monkeypatch.context() as fault:
            fault.setattr(tpe_root_dispatch, "_search_worker",
                          _partial_tpe_failure if phase == "startup" else _fail_inside_third_candidate)
            source_id, source_run = finish(client.post("/cnn/tpe/orders", json={**interrupted, "idempotency_key": "interrupted"}))
        assert source_run["status"] == "failed"
        source = manager._orders.get_run_with_order(source_id)
        source_files = _files(manager.jobs_dir / source_id)
        if phase == "adaptive":
            logs = sorted((manager.jobs_dir / source_id / "tpe" / "journal").glob("*.json"))
            history = json.loads(logs[-1].read_text())["history"]
            assert sum(e["kind"] == "completed" for e in history) == 2
            assert history[-1]["kind"] in {"pending", "failed"}
            assert history[-1]["number"] >= 2
            assert "inside adaptive third candidate" in source_run["error"]
        child_id, final = finish(client.post("/cnn/tpe/jobs/" + source_id + "/retry",
            json={"idempotency_key": "restore", "reason": "ND continuous comparison"}))
        assert final["status"] == "succeeded"

        def observations(run_id):
            files = sorted((manager.jobs_dir / run_id / "tpe" / "journal").glob("*.json"))
            journal = json.loads(files[-1].read_text())
            return [(e["number"], e["params"], e["kind"], e["value"]) for e in journal["history"]]

        assert observations(child_id) == observations(baseline_id)
        _assert_checkpoint_state_equal(manager.jobs_dir / baseline_id, manager.jobs_dir / child_id,
                                       3 if phase == "adaptive" else 2)
        predictions = []
        for run_id in (baseline_id, child_id):
            card = client.get("/jobs/" + run_id + "/card")
            assert card.status_code == 200
            assert card.json()["extra"]["component_definition"] == params["component_definition"]
            model = client.get("/jobs/" + run_id + "/model")
            assert model.status_code == 200
            session = ort.InferenceSession(model.content, providers=["CPUExecutionProvider"])
            predictions.append(session.run(None, {"grids": data["test_grids"].reshape(5, -1)})[0])
        np.testing.assert_array_equal(predictions[0], predictions[1])
        assert manager._orders.get_run_with_order(source_id) == source
        assert _files(manager.jobs_dir / source_id) == source_files
        assert len(manager._orders.list_runs()) == 3
        assert not manager._futures and not manager._cancel_tokens
