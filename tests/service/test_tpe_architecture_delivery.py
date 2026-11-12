"""Owned Windows architecture selection to final card and executable ONNX."""

import json
import os

import numpy as np
import onnxruntime as ort
import pytest

from dsnnml.service.order_repository import ProductionOrderRepository, ReadOnlyRunRepository
from dsnnml.service.tpe_completion import complete_tpe_run, load_completed_tpe_run
from dsnnml.service.tpe_order_contract import CONTRACT
from dsnnml.service.tpe_root_dispatch import execute_root_delivery
from scripts.generate_cnn_nd_samples import arrays
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_architecture_execution import compiled_architecture


@pytest.mark.skipif(os.name != "nt", reason="Windows owned CPU architecture delivery")
@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_real_architecture_root_delivery_binds_selected_definition(tmp_path, dimension):
    compiled = compiled_architecture(tmp_path, dimension)
    order, root = compiled["order"], tmp_path / "run"
    repository = ProductionOrderRepository(tmp_path)
    run = {"job_id": "run", "order_id": order["order_id"], "status": "pending", "device": "cpu",
           "root_job_id": "run", "source_job_id": "", "attempt": 1,
           "delivery_options": {}, "internal_execution_contract": CONTRACT}
    repository.reserve(order=order, job_id="run", request_fingerprint="architecture-delivery-test",
                       idempotency_key=None, initial_run=run)
    repository.upsert_run({**run, "status": "running"})
    (root / "order.json").write_text(json.dumps(order))
    (root / "status.json").write_text(json.dumps(repository.get_run("run")))
    execute_root_delivery(repository, tmp_path, "run")
    assert repository.get_run("run")["status"] == "running"
    final, reused = complete_tpe_run(repository, tmp_path, "run")
    assert not reused and final["status"] == "succeeded"
    before = _files(root)
    loaded = load_completed_tpe_run(ReadOnlyRunRepository(repository.db_path), tmp_path, "run")
    assert loaded["run"] == final and _files(root) == before
    card = loaded["evidence"]["final_card"]
    logs = sorted((root / "tpe/journal").glob("*.json"))
    journal = json.loads(logs[-1].read_text())
    receipts = journal["receipts"]
    assert len(receipts) == 2
    selected = min(receipts, key=lambda r: (r["record"]["best_val_loss"], r["record"]["trial"]))
    definition = selected["record"]["parameters"]["component_definition"]
    assert card["extra"]["component_definition"] == definition
    assert definition in compiled["spec"]["space"]["component_definition"]
    session = ort.InferenceSession(str(root / "onnx/blackbox_step.onnx"), providers=["CPUExecutionProvider"])
    data = arrays(dimension)["test_grids"]
    for size in (1, 3):
        prediction = session.run(None, {"grids": data[:size].reshape(size, -1)})[0]
        assert prediction.shape == (size, 2) and np.isfinite(prediction).all()
    assert _files(root) == before
