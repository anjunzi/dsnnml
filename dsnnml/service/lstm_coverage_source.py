"""Owned LSTM completion evidence surrounding isolated window inspection."""

import hashlib
import json
import re
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactBindingSet
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.initialization import execution_config_digest
from dsnnml.domain.lstm_incremental import lstm_candidate_node
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.lstm_coverage_worker import MAX_DATA_BYTES, MAX_SNAPSHOT_BYTES, inspect_isolated
from dsnnml.service.parent_snapshot import _stage_snapshot_location
from dsnnml.service.pod_projection_execution import _read
from dsnnml.service.sensitivity_source import _digest
from dsnnml.service.stage_manifest import stage_fingerprint


def read_lstm_coverage_source(repository, jobs_root, job_id, *, read_guard=None):
    from dsnnml.inference.storage_scope import require_independent_path

    guard = read_guard or require_independent_path

    def read(path, limit):
        guard(path)
        value = _read_file(path, limit, missing_code="COVERAGE_RUN_SOURCE_INVALID")
        guard(path)
        return value

    if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", job_id):
        raise ValueError("invalid LSTM Run identity")
    original = repository.get_run_with_order(job_id)
    if not original:
        raise ValueError("LSTM Run not found")
    run, order = original["run"], original["order"]
    if (run.get("job_id") != job_id or run.get("status") != "succeeded" or run.get("device") != "cpu"
            or run.get("order_id") != order.get("order_id") or not order.get("order_id")
            or order.get("requested_delivery_format") != "onnx" or run.get("internal_execution_contract")
            or run.get("delivery_options") != order.get("delivery_options", {})):
        raise ValueError("requires successful owned CPU LSTM ONNX Run")
    root = Path(jobs_root).absolute() / job_id
    for filename, expected in (("order.json", order), ("status.json", run)):
        saved = json.loads(read(root / filename, 8 * 1024 * 1024))
        if (filename == "order.json" and saved != expected
                or filename == "status.json" and any(saved.get(k) != expected.get(k)
                    for k in ("job_id", "order_id", "status", "device", "delivery_options", "internal_execution_contract"))):
            raise ValueError("LSTM disk replica differs from authoritative record")
    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    node = lstm_candidate_node(graph)
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    if not profile.graph_native_blackbox:
        raise ValueError("requires graph-native LSTM")
    bindings = ArtifactBindingSet.from_raw(graph, order["data_bindings"])
    inputs = bindings.for_node(node.node_id)
    if set(order["data_bindings"]) != {node.node_id + ".training_data"} or set(inputs) != {"training_data"}:
        raise ValueError("requires one fixed LSTM data source")
    artifact = inputs["training_data"]
    if artifact.format not in ("parquet", "application/parquet") or not re.fullmatch(r"sha256:[0-9a-f]{64}", artifact.checksum):
        raise ValueError("requires checksum-pinned Parquet")
    fingerprint = stage_fingerprint(profile, "LSTMBlackbox", node_id=node.node_id, inputs=inputs,
        execution_parameters={**order.get("delivery_options", {}), "__graph_process_contract__": "2.0"},
        config_digest=execution_config_digest(profile, order))
    stage, hashes, snapshot = None, {}, None
    for key in ("native_snapshot", "onnx_step_model"):
        path, size, manifest = _stage_snapshot_location(root, "LSTMBlackbox", key, read_guard=guard)
        if (stage is not None and stage != manifest or manifest.get("execution_fingerprint") != fingerprint
                or manifest.get("node_id") != node.node_id or manifest.get("stage_id") != profile.stage_id("LSTMBlackbox")
                or manifest["execution_runtime"].get("device") != "cpu"):
            raise ValueError("LSTM completed stage differs from authoritative execution")
        stage = manifest
        raw = read(path, MAX_SNAPSHOT_BYTES)
        digest = hashlib.sha256(raw).hexdigest()
        if len(raw) != size or manifest["artifact_integrity"][key]["sha256"] != digest:
            raise ValueError("LSTM completion artifact changed")
        hashes[key] = digest
        if key == "native_snapshot":
            snapshot = raw
    local = artifact.local_uri_path()
    if local is not None:
        guard(local)
    data = _read(artifact, MAX_DATA_BYTES)
    if local is not None:
        guard(local)
    if repository.get_run_with_order(job_id) != original:
        raise ValueError("LSTM authority changed during source read")
    evidence = {"job_id": job_id, "order_id": order["order_id"], "order_sha256": _digest(order),
                "run_sha256": _digest(run), "stage_sha256": _digest(stage), "execution_fingerprint": fingerprint,
                "snapshot_sha256": hashes["native_snapshot"], "model_sha256": hashes["onnx_step_model"],
                "dataset_sha256": hashlib.sha256(data).hexdigest()}
    return order, snapshot, data, evidence


def evaluate_lstm_run_coverage(repository, jobs_root, job_id, *, dataset_sha256, split, columns, parameters,
                               check_cancelled=None, read_guard=None):
    if check_cancelled is not None:
        check_cancelled()
    order, snapshot, data, evidence = read_lstm_coverage_source(repository, jobs_root, job_id, read_guard=read_guard)
    if dataset_sha256 != evidence["dataset_sha256"]:
        raise ValueError("requested dataset differs from LSTM source")
    body = dict(order=order, snapshot_sha256=evidence["snapshot_sha256"], dataset_sha256=dataset_sha256,
                split=split, columns=columns, parameters=parameters)
    options = {} if check_cancelled is None else {"check_cancelled": check_cancelled}
    numerical = inspect_isolated(snapshot, data, body, **options)
    if check_cancelled is not None:
        check_cancelled()
    _, _, _, refreshed = read_lstm_coverage_source(repository, jobs_root, job_id, read_guard=read_guard)
    if refreshed != evidence:
        raise ValueError("LSTM source changed during numerical coverage inspection")
    if check_cancelled is not None:
        check_cancelled()
    report = {"contract": "service-lstm-run-coverage-v1", "run_binding": evidence, "numerical": numerical,
              "window_dataset_binding_verified": True, "optimizer_visits_verified": False,
              "persisted": False, "created_jobs": 0}
    report["report_sha256"] = _digest(report)
    return report
