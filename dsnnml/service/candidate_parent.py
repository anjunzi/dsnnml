"""Bounded read-only submission prerequisites, shared by preview and admission."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class CandidateParentError(ValueError):
    code: str
    message_zh: str
    http_status: int


def _read_file(path: Path, limit: int, *, missing_code: str) -> bytes:
    # Reject symlinks/junction ancestors; the job directory belongs to this service.
    if path.resolve() != path.absolute():
        raise CandidateParentError("PARENT_ARTIFACT_INVALID", "父制品路径不属于服务内原始目录。", 409)
    if not path.is_file():
        raise CandidateParentError(missing_code, "缺少父任务配方、原生快照或 ONNX。",
                                   422 if missing_code == "CANDIDATE_PARENT_UNSUPPORTED" else 409)
    if path.stat().st_size > limit:
        raise CandidateParentError("PARENT_ARTIFACT_INVALID", "父制品超过允许读取的大小上限。", 409)
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if not data or len(data) > limit:
        raise CandidateParentError("PARENT_ARTIFACT_INVALID", "父制品为空或读取时超过大小上限。", 409)
    return data


def inspect_candidate_parent(
    parent: dict[str, Any], order_path: Path, model_path: Path,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Return a parsed order and observed hashes, not a weight/data eligibility proof."""
    if parent.get("status") != "succeeded":
        raise CandidateParentError("PARENT_NOT_SUCCEEDED", "父任务必须成功完成。", 409)
    try:
        if order_path.absolute().parent.name != parent.get("job_id"):
            raise CandidateParentError("PARENT_ARTIFACT_INVALID", "父任务与制品目录身份不一致。", 409)
        if model_path.absolute() != order_path.absolute().parent / "onnx/blackbox_step.onnx":
            raise CandidateParentError("PARENT_ARTIFACT_INVALID", "父模型不在规定的服务内位置。", 409)
        order = json.loads(_read_file(order_path, 8 * 1024 * 1024, missing_code="CANDIDATE_PARENT_UNSUPPORTED"))
        nodes = order["recipe_snapshot"]["nodes"]
        is_field = isinstance(nodes, list) and any(isinstance(node, dict) and node.get("component") == "GNNTopologyModel" for node in nodes)
        is_temporal = (isinstance(nodes, list) and len(nodes) == 3
                       and {node.get("component") for node in nodes if isinstance(node, dict)} == {"PODReducer", "LSTMBlackbox", "PODDecoder"})
        expected_size = None
        if is_temporal:
            from dsnnml.domain.model_graph import ModelGraph
            from dsnnml.domain.temporal_incremental import temporal_candidate_nodes
            from dsnnml.service.parent_snapshot import _temporal_snapshot_location

            try:
                temporal_candidate_nodes(ModelGraph.from_dict(order["recipe_snapshot"]))
            except ValueError as exc:
                raise CandidateParentError("CANDIDATE_PARENT_UNSUPPORTED", "同网格候选仅支持固定 POD/LSTM/解码器的一步场配方。", 422) from exc
            temporal_location = _temporal_snapshot_location(order_path.parent)
            checkpoint, expected_size, _ = temporal_location
        elif is_field:
            components = {node.get("component") for node in nodes if isinstance(node, dict)}
            required = {"PODReducer", "GNNTopologyModel", "PODDecoder"}
            if not ((len(nodes) == 3 and components == required)
                    or (len(nodes) == 4 and components == required | {"PINNConstraint"})):
                raise CandidateParentError("CANDIDATE_PARENT_UNSUPPORTED", "GNN 候选仅支持固定 POD/GNN/解码器，可附一个固定规则 PINN 节点。", 422)
            from dsnnml.domain.gnn_incremental import field_candidate_nodes
            from dsnnml.domain.model_graph import ModelGraph
            from dsnnml.service.parent_snapshot import _gnn_snapshot_location

            try:
                field_candidate_nodes(ModelGraph.from_dict(order["recipe_snapshot"]))
            except ValueError as exc:
                raise CandidateParentError("CANDIDATE_PARENT_UNSUPPORTED", "GNN 候选须为非 HPO 固定场代理；可选 PINN 仅支持冻结的正权重单变量场规则。", 422) from exc
            checkpoint, expected_size = _gnn_snapshot_location(order_path.parent)
        elif (
            not isinstance(nodes, list) or len(nodes) != 1
            or nodes[0]["component"] not in {"CNNFieldEncoder", "LSTMBlackbox", "TransformerAnomalyDetector"}
            or not isinstance(nodes[0].get("parameters"), dict)
            or "hpo" in nodes[0]["parameters"]
        ):
            raise CandidateParentError("CANDIDATE_PARENT_UNSUPPORTED", "仅支持独立非 HPO 的 CNN、无 PINN LSTM 或 Transformer 父模型。", 422)
        else:
            checkpoint = order_path.parent / {"CNNFieldEncoder": "cnn/cnn_field.pt", "LSTMBlackbox": "lstm/lstm_blackbox.pt",
                                              "TransformerAnomalyDetector": "anomaly/transformer_anomaly.pt"}[nodes[0]["component"]]
        hashes = {}
        for key, path in (("checkpoint_sha256", checkpoint), ("model_sha256", model_path)):
            raw = _read_file(path, 128 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING")
            hashes[key] = hashlib.sha256(raw).hexdigest()
            if key == "checkpoint_sha256" and expected_size is not None and len(raw) != expected_size:
                raise ValueError("GNN native snapshot size mismatch")
        if is_field:
            if _gnn_snapshot_location(order_path.parent, hashes) != (checkpoint, expected_size):
                raise ValueError("GNN native snapshot manifest changed")
        if is_temporal and _temporal_snapshot_location(order_path.parent, hashes) != temporal_location:
            raise ValueError("temporal snapshot manifest changed")
        return order, hashes
    except CandidateParentError:
        raise
    except (KeyError, TypeError, ValueError, OSError, RecursionError) as exc:
        # Do not include file paths, raw snapshot text, or OS messages in API output.
        raise CandidateParentError("PARENT_ARTIFACT_INVALID", "父任务配方或制品不可安全读取。", 409) from exc


def candidate_parent_report(parent, order_path, model_path):
    result = {
        "schema_version": "1.0", "job_id": parent["job_id"],
        "check_scope": "submission_prerequisites", "eligible": False,
        "parent_eligibility": "not_fully_evaluated",
        "pending_checks": ["snapshot_tensor_state", "normalization", "new_dataset_compatibility", "training_preflight"],
        "observed_hashes": {}, "issues": [],
    }
    try:
        order, hashes = inspect_candidate_parent(parent, order_path, model_path)
        if any(node.get("component") == "PINNConstraint" for node in order["recipe_snapshot"]["nodes"]):
            result["pending_checks"].append("frozen_parent_physics_contract")
        if {node.get("component") for node in order["recipe_snapshot"]["nodes"]} == {"PODReducer", "LSTMBlackbox", "PODDecoder"}:
            result["pending_checks"].extend(["frozen_parent_pod", "coefficient_normalization", "temporal_window_and_sampling_interval"])
        result.update(eligible=True, observed_hashes=hashes)
    except CandidateParentError as exc:
        result["issues"] = [{"code": exc.code, "description_zh": exc.message_zh}]
    return result


def candidate_recipe(order, job_id, hashes, body):
    """One recipe construction rule for candidate submission and validation."""
    recipe = copy.deepcopy(order["recipe_snapshot"])
    node = next((node for node in recipe["nodes"] if node["component"] in {"GNNTopologyModel", "LSTMBlackbox"}), recipe["nodes"][0])
    node["parameters"].update(
        **{key: body[key] for key in ("epochs", "batch_size", "lr", "seed")},
        incremental={"parent_job_id": job_id, **hashes, "reason": body["reason"]},
    )
    if body.get("assessment") is not None:
        node["parameters"]["incremental"]["assessment"] = body["assessment"]
    return recipe
