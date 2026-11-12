"""Bind a completed service-owned CNN to frozen temporal feature extraction.

Called inside a timed preview child or a supervised execution worker, never
directly on arbitrary uploaded snapshots. File budgets are not an RSS sandbox.
"""

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

from dsnnml.domain.cnn_features import cnn_feature_contract
from dsnnml.domain.cnn_geometry import ALL_AXES, spatial_dimension, spatial_shape
from dsnnml.domain.cnn_temporal import temporal_parameters
from dsnnml.service.candidate_parent import _read_file, inspect_candidate_parent
from dsnnml.service.parent_snapshot import _stage_snapshot_location, read_pinned_snapshot


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def load_cnn_temporal_source(parent, parameters, dataset_sha256, *, expected_source_identity=None):
    """Return an owned frozen encoder and evidence; no training or source writes.

    `parent` must be resolved by the service from a job ID, not a public path.
    Evidence pins bytes and semantics, not training-data independence or quality.
    Re-run this check at execution; a previous preview is not a permit.
    """
    import torch

    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.models.cnn_designed import build_cnn_model
    from dsnnml.models.cnn_features import FrozenCNNFeatures
    from dsnnml.service.cnn_execution import _parameters
    from dsnnml.service.cnn_incremental import validate_parent_snapshot

    parent = Path(parent).absolute()
    if parent != parent.resolve() or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", parent.name):
        raise ValueError("invalid owned CNN source directory")
    params = temporal_parameters(parameters)
    for digest in (dataset_sha256, expected_source_identity):
        if digest is not None and (not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)):
            raise ValueError("invalid pinned digest")
    if dataset_sha256 is None:
        raise ValueError("a validated temporal dataset digest is required")
    order_path, status_path = parent / "order.json", parent / "status.json"
    order_bytes = _read_file(order_path, 8 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING")
    status_bytes = _read_file(status_path, 8 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING")
    status = json.loads(status_bytes)
    if not isinstance(status, dict) or status.get("job_id") != parent.name:
        raise ValueError("source job identity mismatch")
    order, hashes = inspect_candidate_parent(status, order_path, parent / "onnx/blackbox_step.onnx")
    if order != json.loads(order_bytes):
        raise ValueError("source order changed during inspection")
    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    nodes = order["recipe_snapshot"]["nodes"]
    if len(nodes) != 1 or nodes[0]["component"] != "CNNFieldEncoder":
        raise ValueError("temporal source requires standalone non-HPO CNN")
    node = nodes[0]
    source_parameters = _parameters(SimpleNamespace(parameters=node["parameters"]))
    if (spatial_dimension(source_parameters) != spatial_dimension(params)
            or spatial_shape(source_parameters) != spatial_shape(params)):
        raise ValueError("temporal data and CNN physical axes disagree: spatial shape")
    for key in ("input_variables",):
        if source_parameters[key] != params[key]:
            raise ValueError("temporal data and CNN physical axes disagree: " + key)

    native = _stage_snapshot_location(parent, "CNNFieldEncoder", "checkpoint", hashes)
    model = _stage_snapshot_location(parent, "CNNFieldEncoder", "model", {"checkpoint_sha256": hashes["model_sha256"]})
    manifest = native[2]
    if (manifest != model[2] or manifest["node_id"] != node["node_id"]
            or native[0] != parent / "cnn/cnn_field.pt" or model[0] != parent / "onnx/blackbox_step.onnx"):
        raise ValueError("source files must belong to the same completed CNN stage")
    # Readers compare actual bytes to the stage's pinned hashes. Check sizes too.
    if native[0].stat().st_size != native[1] or model[0].stat().st_size != model[1]:
        raise ValueError("source artifact size mismatch")
    payload = read_pinned_snapshot(parent, {"parent_job_id": parent.name, **hashes,
        "reason": "frozen temporal encoder source verification"}, "CNNFieldEncoder")
    if (not isinstance(payload, dict) or payload.get("parameters") != source_parameters
            or payload.get("node_id") != node["node_id"]
            or not isinstance(manifest.get("execution_fingerprint"), str)
            or not re.fullmatch("[0-9a-f]{64}", manifest["execution_fingerprint"])
            or payload.get("execution_fingerprint") != manifest["execution_fingerprint"]):
        raise ValueError("source snapshot/order/stage identity mismatch")
    with torch.device("meta"):
        source = build_cnn_model(source_parameters)
    if sum(v.numel() for v in source.parameters()) > 5_000_000:
        raise ValueError("temporal CNN source exceeds 5000000 parameters")
    if payload.get("config") != vars(source.config):
        raise ValueError("source declared config differs from its constructor")
    mean, scale, _, _ = validate_parent_snapshot(payload, source_parameters, source.state_dict(), dataset_sha256)
    # No random initialization: allocate empty CPU storage, then strict-load all
    # validated tensors (including the unused regression head) before extraction.
    source.to_empty(device="cpu")
    source.load_state_dict(payload["state_dict"], strict=True)
    encoder = FrozenCNNFeatures(source, mean, scale, grid_shape=spatial_shape(params))
    allowed = {"input_variables", "output_variables", *ALL_AXES, "channels", "kernel_size", "component_definition"}
    structure = {key: value for key, value in source_parameters.items() if key in allowed}
    feature = cnn_feature_contract(structure)
    evidence = {"contract": "cnn-temporal-source-v1", "source_job_id": parent.name,
        "node_id": node["node_id"], "order_sha256": hashlib.sha256(order_bytes).hexdigest(), **hashes,
        "stage_sha256": _hash(manifest), "execution_fingerprint": manifest["execution_fingerprint"],
        "source_dataset_sha256": payload["dataset_sha256"], "structure": structure,
        "input_mean": mean.tolist(), "input_scale": scale.tolist(),
        "feature_contract": feature}
    identity = _hash(evidence)
    if expected_source_identity is not None and identity != expected_source_identity:
        raise ValueError("pinned source identity no longer matches")
    # Detect changes while decoding/constructing; the encoder owns its read bytes.
    if (_read_file(order_path, 8 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING") != order_bytes
            or _read_file(status_path, 8 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING") != status_bytes
            or _stage_snapshot_location(parent, "CNNFieldEncoder", "checkpoint", hashes) != native
            or _stage_snapshot_location(parent, "CNNFieldEncoder", "model", {"checkpoint_sha256": hashes["model_sha256"]}) != model):
        raise ValueError("source evidence changed during verification")
    return encoder, {**evidence, "source_identity": identity, "source_weights_verified": True,
        "encoder_data_independence_verified": False, "production_training_supported": True,
        "warnings_zh": ["数据摘要不同不证明样本、轨迹或采集来源独立；候选祖先数据亦未逐代核验。",
                        "来源预检不授予生产训练或发布资格；执行时必须重新核验固定身份。"]}
