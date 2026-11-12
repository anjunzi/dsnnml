"""Real owned Windows worker exits; synthetic journals, no model training."""

import json
import os

import pytest

from dsnnml.service.anomaly_search_evidence import search_identity
from dsnnml.service.anomaly_search_plan import plan_anomaly_search
from dsnnml.service.anomaly_search_supervision import inspect_anomaly_failure
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionEnvelope,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from tests.service.test_anomaly_search_execution import context


def failed_search(context):
    root = context.runtime.local_workspace() / "anomaly-search"
    root.mkdir()
    sha = "0" * 64
    state = dict(schema_version="1.1", phase="failed", run_id=context.runtime.run_id,
        node_id=context.node_id, dataset_sha256=sha, elapsed_seconds=0.,
        search_identity=search_identity(context, sha, plan_anomaly_search(context)))
    (root / "progress.json").write_text(json.dumps(state), encoding="utf-8")
    raise RuntimeError("synthetic Transformer preparation failure")


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job evidence only")
def test_real_reported_worker_exit_is_sealed_and_tampering_rejected(tmp_path):
    source = context(tmp_path)
    envelope = NodeExecutionEnvelope(graph_id="anomaly-search-test", component=source.component,
        node_id=source.node_id, stage_id=source.stage_id, input_ports=("training_data",),
        output_ports=("anomaly_scores",), inputs=source.inputs, parameters=source.parameters,
        execution_fingerprint=source.execution_fingerprint)
    request = NodeExecutionRequest(request_id="anomaly-supervised-test", envelope=envelope, runtime=source.runtime)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(source.component, failed_search))
    with pytest.raises(NodeExecutionError, match="synthetic Transformer"):
        NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(registry, request)
    receipt = inspect_anomaly_failure(request)
    assert receipt["tree_observation"]["active_processes"] == 0
    assert receipt["tree_observation"]["exitcode"] == 0
    assert receipt["elapsed_seconds_upper_bound"] > 0 and receipt["recovery_authorized"] is False
    root = source.runtime.local_workspace() / "anomaly-search"
    path = root / "progress.json"
    before = path.read_bytes()
    path.write_bytes(before + b" ")
    with pytest.raises(ValueError, match="evidence differs"):
        inspect_anomaly_failure(request)
    path.write_bytes(before)
    path = root / "supervised-exit.json"
    value = json.loads(path.read_bytes())
    value["tree_observation"]["active_processes"] = 1
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="tree observation"):
        inspect_anomaly_failure(request)
    value["tree_observation"]["active_processes"] = 0
    for elapsed in (-1, True, float("inf"), 10 ** 1000):
        value["elapsed_seconds_upper_bound"] = elapsed
        path.write_text(json.dumps(value), encoding="utf-8")
        with pytest.raises(ValueError):
            inspect_anomaly_failure(request)
