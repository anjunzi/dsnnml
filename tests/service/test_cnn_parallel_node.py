"""Existing node worker contains two minimal CPU candidate workers and export."""

import hashlib
import json

import numpy as np
import onnx  # noqa: F401
import onnxruntime as ort
import pytest

from dsnnml.service.cnn_parallel_pipeline import execute_parallel_search
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionEnvelope,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from tests.service.test_cnn_resume import _context, _data
from tests.service.test_cnn_search import spec


def test_nested_node_process_delivers_and_same_run_cannot_restart(tmp_path):
    context = _context(tmp_path / "run", _data(tmp_path / "data.npz"),
        parameters={"epochs": 1, "hpo": spec()})
    envelope = NodeExecutionEnvelope(graph_id="parallel-test", component=context.component,
        node_id=context.node_id, stage_id=context.stage_id, input_ports=("training_data",),
        output_ports=("predictions",), inputs=context.inputs, parameters=context.parameters,
        execution_fingerprint=context.execution_fingerprint)
    request = NodeExecutionRequest(request_id="parallel-test-request", envelope=envelope, runtime=context.runtime)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", execute_parallel_search))
    executor = NodeProcessExecutor(timeout_seconds=90, require_parent_death_containment=True)
    result = executor.execute(registry, request)
    root = tmp_path / "run"
    state = json.loads(next((root / "hpo").glob("*/parallel-search-state.json")).read_bytes())
    assert state["phase"] == "delivered" and state["reserved_epochs"] == 2
    assert len(state["worker_exits"]) == 2
    session = ort.InferenceSession(result.artifacts["model"], providers=["CPUExecutionProvider"])
    input_info = session.get_inputs()[0]
    shape = [dim if isinstance(dim, int) else 1 for dim in input_info.shape]
    prediction = session.run(None, {input_info.name: np.zeros(shape, dtype=np.float32)})[0]
    assert prediction.shape == (1, 2) and np.isfinite(prediction).all()
    before = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
    with pytest.raises(NodeExecutionError, match="already has a search attempt"):
        executor.execute(registry, request)
    assert {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()} == before
