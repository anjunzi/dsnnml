"""Worker-only snapshot/window checks; caller must establish Run authority."""

import copy
import hashlib

import torch

from dsnnml.analysis.temporal_coverage import window_row_coverage
from dsnnml.domain.artifacts import ArtifactBindingSet
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.lstm_incremental import lstm_candidate_node
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.blackbox_execution import (
    blackbox_constraints,
    blackbox_preprocessing,
    build_graph_native_blackbox_config,
)
from dsnnml.service.lstm_candidate_data import open_lstm_candidate_data
from dsnnml.service.lstm_snapshot import model_configuration, validate_lstm_snapshot
from dsnnml.service.parent_snapshot import decode_snapshot_bytes
from dsnnml.service.sensitivity_source import _digest
from dsnnml.training.builder import build_model, build_parquet_config
from dsnnml.training.parquet_data import _read_one


def inspect_windows(body, snapshot, data_path, workspace):
    """Use fixed local bytes only; no weight installation, forward or fit."""
    if hashlib.sha256(snapshot).hexdigest() != body["snapshot_sha256"]:
        raise ValueError("LSTM snapshot bytes differ")
    order = copy.deepcopy(body["order"])
    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    node = lstm_candidate_node(graph)
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    key = node.node_id + ".training_data"
    artifact = order["data_bindings"][key]
    if set(order["data_bindings"]) != {key} or artifact.get("checksum") != "sha256:" + body["dataset_sha256"]:
        raise ValueError("LSTM data binding differs from fixed input bytes")
    artifact["uri"] = data_path.as_uri()
    bindings = ArtifactBindingSet.from_raw(graph, order["data_bindings"])
    cfg = build_graph_native_blackbox_config(profile, bindings, job_id="coverage", job_dir=workspace)
    config = build_parquet_config(cfg)
    constraints = blackbox_constraints(cfg, config.input_variables, config.output_variables)
    preprocessing = blackbox_preprocessing(cfg, config, constraints)
    payload = decode_snapshot_bytes(snapshot)
    with torch.device("meta"):
        model = build_model(cfg)
    configuration = model_configuration(model)
    validate_lstm_snapshot(payload, configuration, preprocessing, model.state_dict())
    # These declarations come from the parsed execution graph. They permit
    # reuse of the bounded reader; they are not external provenance evidence.
    artifact["metadata"] = {"contract_id": "timeseries-supervised-v1", "dataset_version": "coverage-fixed-bytes",
                            "input_variables": config.input_variables, "output_variables": config.output_variables}
    with open_lstm_candidate_data(artifact, config) as (_, loaders, fingerprint):
        if fingerprint != payload["dataset_fingerprint"]:
            raise ValueError("LSTM actual window tensors differ from snapshot fingerprint")
        counts = [len(loader.dataset) for loader in loaders]
        del loaders
        inputs, _ = _read_one(data_path, config.variable_mapping, config.input_variables, config.output_variables)
        columns = body["columns"]
        if (not isinstance(columns, list) or not 1 <= len(columns) <= 16
                or any(type(c) is not int or not 0 <= c < inputs.shape[1] for c in columns)
                or len(set(columns)) != len(columns)):
            raise ValueError("invalid normalized LSTM input column indices")
        result = window_row_coverage(inputs[:, columns], seq_len=config.seq_len, stride=config.stride,
            ratios=[config.train_ratio, config.val_ratio, config.test_ratio], split=body["split"], parameters=body["parameters"])
    report = {"contract": "lstm-coverage-numerical-v1", "snapshot_sha256": body["snapshot_sha256"],
            "dataset_sha256": body["dataset_sha256"], "window_fingerprint": fingerprint,
            "configuration_sha256": _digest(configuration), "preprocessing_sha256": _digest(preprocessing),
            "split_window_counts": counts, "columns": list(columns),
            "input_variables": [config.input_variables[c] for c in columns], "result": result,
            "run_authority_verified": False, "request_sha256": _digest(body)}
    report["report_sha256"] = _digest(report)
    return report
