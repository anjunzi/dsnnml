"""Actual owned multi-architecture recovery versus continuous CPU training."""

import copy
import json
import os

import numpy as np
import onnxruntime as ort
import pytest

from dsnnml.service import tpe_root_dispatch
from dsnnml.service.job_manager import JobManager
from dsnnml.service.tpe_admission import submit
from dsnnml.service.tpe_retry_admission import submit_retry
from scripts.generate_cnn_nd_samples import arrays
from scripts.generate_cnn_tpe_architecture_samples import generate
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_architecture_execution import compiled_architecture
from tests.service.test_tpe_nd_retry_api import (
    _assert_checkpoint_state_equal,
    _fail_inside_third_candidate,
)
from tests.service.test_tpe_supervision import _partial_tpe_failure


@pytest.mark.skipif(os.name != "nt", reason="Real owned CPU architecture recovery")
@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("phase", ["startup", "adaptive"])
def test_real_architecture_recovery_matches_continuous(tmp_path, monkeypatch, dimension, phase):
    if phase == "adaptive":
        sample = generate(tmp_path / "sample", dimension, adaptive=True)
        order = json.loads((sample / "order.json").read_text(encoding="utf-8"))
    else:
        order = compiled_architecture(tmp_path, dimension)["order"]
    params = order["recipe_snapshot"]["nodes"][0]["parameters"]
    params["epochs"] = 2
    params["hpo"]["timeout_seconds"] = 300
    manager = JobManager(tmp_path / "jobs")
    try:
        def finish(submission):
            initial, replayed = submission
            assert not replayed
            run_id = initial["job_id"]
            with manager._lock:
                future = manager._futures[run_id]
            future.result(timeout=600)
            return run_id, manager._orders.get_run(run_id)

        baseline_id, baseline = finish(submit(manager, order, idempotency_key="continuous", allowed_roots=[tmp_path]))
        assert baseline["status"] == "succeeded"
        interrupted = copy.deepcopy(order)
        interrupted["order_id"] = "architecture-interrupted"
        with monkeypatch.context() as fault:
            fault.setattr(tpe_root_dispatch, "_search_worker",
                          _fail_inside_third_candidate if phase == "adaptive" else _partial_tpe_failure)
            source_id, failed = finish(submit(manager, interrupted, idempotency_key="interrupted", allowed_roots=[tmp_path]))
        failure = "owned failure inside adaptive third candidate" if phase == "adaptive" else "owned partial TPE failure"
        assert failed["status"] == "failed" and failure in failed["error"]
        source = manager._orders.get_run_with_order(source_id)
        source_files = _files(manager.jobs_dir / source_id)
        child_id, final = finish(submit_retry(manager, source_id, idempotency_key="resume",
                                              reason="architecture comparison", allowed_roots=[tmp_path]))
        assert final["status"] == "succeeded"

        def observations(run_id):
            logs = sorted((manager.jobs_dir / run_id / "tpe/journal").glob("*.json"))
            return json.loads(logs[-1].read_text())["history"]

        def values(history):
            return [(e["number"], e["params"], e["kind"], e["value"]) for e in history]

        assert values(observations(baseline_id)) == values(observations(child_id))
        expected_trials = 3 if phase == "adaptive" else 2
        completed = [event for event in observations(child_id) if event["kind"] == "completed"]
        assert len(completed) == expected_trials
        assert len({event["params"]["component_definition"]["definition_sha256"] for event in completed}) == expected_trials
        if phase == "adaptive":
            assert completed[-1]["number"] >= params["hpo"]["startup_trials"]
        _assert_checkpoint_state_equal(manager.jobs_dir / baseline_id, manager.jobs_dir / child_id, expected_trials)
        cards, predictions = [], []
        for run_id in (baseline_id, child_id):
            root = manager.jobs_dir / run_id
            cards.append(json.loads((root / "tpe-completion/card.json").read_text())["extra"]["component_definition"])
            session = ort.InferenceSession(str(root / "onnx/blackbox_step.onnx"), providers=["CPUExecutionProvider"])
            predictions.append(session.run(None, {"grids": arrays(dimension)["test_grids"].reshape(5, -1)})[0])
        assert cards[0] == cards[1] and cards[0] in params["hpo"]["search_space"]["component_definition"]
        np.testing.assert_array_equal(predictions[0], predictions[1])
        assert manager._orders.get_run_with_order(source_id) == source
        assert _files(manager.jobs_dir / source_id) == source_files
        replay, reused = submit_retry(manager, source_id, idempotency_key="resume", reason="architecture comparison",
                                      allowed_roots=[tmp_path])
        assert reused and replay["job_id"] == child_id
        assert len(manager._orders.list_runs()) == 3 and not manager._futures and not manager._cancel_tokens
    finally:
        manager.shutdown()
