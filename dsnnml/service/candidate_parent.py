"""Bounded read-only submission prerequisites, shared by preview and admission."""

from __future__ import annotations

import copy
import hashlib
import json
import typing as _typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class CandidateParentError(ValueError):
    code: str
    message_zh: str
    http_status: int


def _read_file(path: Path, limit: int, *, missing_code: str, read_guard=None) -> bytes:
    if read_guard is not None:
        read_guard(path)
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
    if read_guard is not None:
        read_guard(path)
    if not data or len(data) > limit:
        raise CandidateParentError("PARENT_ARTIFACT_INVALID", "父制品为空或读取时超过大小上限。", 409)
    return data


def inspect_candidate_parent(
    parent: _typing.Dict[str, Any], order_path: Path, model_path: Path,
    *, allow_joint_preview: bool = False, read_guard=None,
) -> _typing.Tuple[_typing.Dict[str, Any], _typing.Dict[str, str]]:
    """Read prerequisites, not a weight/data eligibility proof or submission grant.

    Joint is accepted only by service-selected previews and the guarded Joint
    HTTP adapter/lifecycle. Generic submission keeps the default closed gate.
    This flag is never part of an HTTP request or user runtime metadata.
    """
    if parent.get("status") != "succeeded":
        raise CandidateParentError("PARENT_NOT_SUCCEEDED", "父任务必须成功完成。", 409)
    from dsnnml.inference.storage_scope import require_independent_path

    guard = read_guard or require_independent_path
    observed_paths = set()

    def check(path):
        guard(path)
        observed_paths.add(path)

    try:
        check(order_path.parent)
        if order_path.absolute().parent.name != parent.get("job_id"):
            raise CandidateParentError("PARENT_ARTIFACT_INVALID", "父任务与制品目录身份不一致。", 409)
        if model_path.absolute() != order_path.absolute().parent / "onnx/blackbox_step.onnx":
            raise CandidateParentError("PARENT_ARTIFACT_INVALID", "父模型不在规定的服务内位置。", 409)
        order_bytes = _read_file(order_path, 8 * 1024 * 1024, missing_code="CANDIDATE_PARENT_UNSUPPORTED", read_guard=check)
        order = json.loads(order_bytes)
        nodes = order["recipe_snapshot"]["nodes"]
        is_joint = (isinstance(nodes, list) and len(nodes) == 1
                    and isinstance(nodes[0], dict) and nodes[0].get("component") == "JointTemporalField")
        is_condition_field = (isinstance(nodes, list) and len(nodes) == 1
                              and isinstance(nodes[0], dict) and nodes[0].get("component") == "FieldSurrogate")
        is_field = isinstance(nodes, list) and any(isinstance(node, dict) and node.get("component") == "GNNTopologyModel" for node in nodes)
        is_temporal = (isinstance(nodes, list) and len(nodes) == 3
                       and {node.get("component") for node in nodes if isinstance(node, dict)} == {"PODReducer", "LSTMBlackbox", "PODDecoder"})
        expected_size = None
        if is_joint:
            if not allow_joint_preview:
                raise CandidateParentError("CANDIDATE_PARENT_UNSUPPORTED", "Joint候选须经过专用受理链路，不能使用通用生产单或跳过权威预检。", 422)
            from dsnnml.service.joint_parent_contract import joint_parent_contract
            from dsnnml.service.parent_snapshot import _stage_snapshot_location

            try:
                profile, _, expected_fp = joint_parent_contract(parent, order)
            except ValueError as exc:
                raise CandidateParentError("CANDIDATE_PARENT_UNSUPPORTED", "Joint父须为成功普通固定模型或服务受理的CPU候选；不接受无受理身份、自定义或HPO配方。", 422) from exc
            native_location = _stage_snapshot_location(order_path.parent, "JointTemporalField", "checkpoint", read_guard=check)
            step_location = _stage_snapshot_location(order_path.parent, "JointTemporalField", "model", read_guard=check)
            checkpoint, expected_size, manifest = native_location
            model_path, step_size, step_manifest = step_location
            if (manifest != step_manifest or manifest["node_id"] != nodes[0]["node_id"]
                    or manifest["stage_id"] != profile.stage_id("JointTemporalField")
                    or expected_fp is not None and manifest.get("execution_fingerprint") != expected_fp):
                raise ValueError("joint native and ONNX must share one completed recipe stage")
        elif is_condition_field:
            if not isinstance(nodes[0].get("parameters"), dict) or "hpo" in nodes[0]["parameters"]:
                raise CandidateParentError("CANDIDATE_PARENT_UNSUPPORTED", "FieldSurrogate 预检只支持固定非 HPO 父配方。", 422)
            from dsnnml.service.parent_snapshot import _stage_snapshot_location

            native_location = _stage_snapshot_location(order_path.parent, "FieldSurrogate", "checkpoint", read_guard=check)
            step_location = _stage_snapshot_location(order_path.parent, "FieldSurrogate", "onnx_step_model", read_guard=check)
            checkpoint, expected_size, manifest = native_location
            model_path, step_size, step_manifest = step_location
            if manifest != step_manifest or manifest["node_id"] != nodes[0]["node_id"]:
                raise ValueError("field native and ONNX must share one completed node stage")
        elif is_temporal:
            from dsnnml.domain.model_graph import ModelGraph
            from dsnnml.domain.temporal_incremental import temporal_candidate_nodes
            from dsnnml.service.parent_snapshot import _temporal_snapshot_location

            try:
                temporal_candidate_nodes(ModelGraph.from_dict(order["recipe_snapshot"]))
            except ValueError as exc:
                raise CandidateParentError("CANDIDATE_PARENT_UNSUPPORTED", "同网格候选仅支持固定 POD/LSTM/解码器的一步场配方。", 422) from exc
            temporal_location = _temporal_snapshot_location(order_path.parent, read_guard=check)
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
            checkpoint, expected_size = _gnn_snapshot_location(order_path.parent, read_guard=check)
        elif (isinstance(nodes, list) and len(nodes) == 2
              and {node.get("component") for node in nodes} == {"LSTMBlackbox", "PINNConstraint"}):
            from dsnnml.domain.lstm_incremental import lstm_candidate_node
            from dsnnml.domain.model_graph import ModelGraph

            try:
                lstm_candidate_node(ModelGraph.from_dict(order["recipe_snapshot"]))
            except ValueError as exc:
                raise CandidateParentError("CANDIDATE_PARENT_UNSUPPORTED", "LSTM物理候选要求固定有效规则、正权重及输出相关约束。", 422) from exc
            checkpoint = order_path.parent / "lstm/lstm_blackbox.pt"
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
            raw = _read_file(path, 128 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING", read_guard=check)
            hashes[key] = hashlib.sha256(raw).hexdigest()
            if key == "checkpoint_sha256" and expected_size is not None and len(raw) != expected_size:
                raise ValueError("native snapshot size mismatch")
            if (is_condition_field or is_joint) and key == "model_sha256" and len(raw) != step_size:
                raise ValueError("field ONNX size mismatch")
        if is_condition_field:
            if (_stage_snapshot_location(order_path.parent, "FieldSurrogate", "checkpoint", hashes, read_guard=check) != native_location
                    or _stage_snapshot_location(order_path.parent, "FieldSurrogate", "onnx_step_model",
                        {"checkpoint_sha256": hashes["model_sha256"]}, read_guard=check) != step_location
                    or _read_file(order_path, 8 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING", read_guard=check) != order_bytes):
                raise ValueError("field parent declarations changed during inspection")
        if is_joint:
            if (_stage_snapshot_location(order_path.parent, "JointTemporalField", "checkpoint", hashes, read_guard=check) != native_location
                    or _stage_snapshot_location(order_path.parent, "JointTemporalField", "model",
                        {"checkpoint_sha256": hashes["model_sha256"]}, read_guard=check) != step_location
                    or _read_file(order_path, 8 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING", read_guard=check) != order_bytes):
                raise ValueError("joint parent declarations changed during inspection")
        if is_field:
            if _gnn_snapshot_location(order_path.parent, hashes, read_guard=check) != (checkpoint, expected_size):
                raise ValueError("GNN native snapshot manifest changed")
        if is_temporal and _temporal_snapshot_location(order_path.parent, hashes, read_guard=check) != temporal_location:
            raise ValueError("temporal snapshot manifest changed")
        for path in observed_paths:
            guard(path)
        return order, hashes
    except CandidateParentError:
        raise
    except (KeyError, TypeError, ValueError, OSError, RecursionError) as exc:
        # Do not include file paths, raw snapshot text, or OS messages in API output.
        raise CandidateParentError("PARENT_ARTIFACT_INVALID", "父任务配方或制品不可安全读取。", 409) from exc


def candidate_parent_report(parent, order_path, model_path, *, authority_check=None, read_guard=None):
    result = {
        "schema_version": "1.0", "job_id": parent["job_id"],
        "submission_status": "not_evaluated",
        "check_scope": "submission_prerequisites", "eligible": False,
        "parent_eligibility": "not_fully_evaluated",
        "pending_checks": ["snapshot_tensor_state", "normalization", "new_dataset_compatibility", "training_preflight"],
        "observed_hashes": {}, "issues": [],
    }
    try:
        if authority_check is not None:
            authority_check()
        order, hashes = inspect_candidate_parent(parent, order_path, model_path, allow_joint_preview=True, read_guard=read_guard)
        if any(node.get("component") == "JointTemporalField" for node in order["recipe_snapshot"]["nodes"]):
            result["submission_status"] = "not_available"
            result["pending_checks"].extend(["joint_dual_network_and_physical_normalization", "frozen_parent_recipe",
                "joint_candidate_order_admission", "joint_candidate_retry_admission"])
        if any(node.get("component") == "FieldSurrogate" for node in order["recipe_snapshot"]["nodes"]):
            result["pending_checks"].extend(["frozen_parent_pod_rbf", "ordered_coordinates", "condition_field_windows", "cpu_only"])
        if any(node.get("component") == "PINNConstraint" for node in order["recipe_snapshot"]["nodes"]):
            result["pending_checks"].append("frozen_parent_physics_contract")
        if {node.get("component") for node in order["recipe_snapshot"]["nodes"]} == {"PODReducer", "LSTMBlackbox", "PODDecoder"}:
            result["pending_checks"].extend(["frozen_parent_pod", "coefficient_normalization", "temporal_window_and_sampling_interval"])
        result.update(eligible=True, observed_hashes=hashes)
        if authority_check is not None:
            authority_check(force=result["submission_status"] == "not_available")
    except CandidateParentError as exc:
        result.update(eligible=False, observed_hashes={})
        if exc.code == "JOINT_PARENT_AUTHORITY_INVALID":
            result["submission_status"] = "not_available"
        result["issues"] = [{"code": exc.code, "description_zh": exc.message_zh}]
    return result


def candidate_recipe(order, job_id, hashes, body):
    """One recipe construction rule for candidate submission and validation."""
    recipe = copy.deepcopy(order["recipe_snapshot"])
    node = next((node for node in recipe["nodes"] if node["component"] in {"GNNTopologyModel", "LSTMBlackbox"}), recipe["nodes"][0])
    source_parameters = copy.deepcopy(node["parameters"])
    joint_interval = body.get("joint_checkpoint_interval_batches")
    if joint_interval is not None:
        if (len(recipe["nodes"]) != 1 or node["component"] != "JointTemporalField"
                or type(joint_interval) is not int or joint_interval < 0):
            raise CandidateParentError("CANDIDATE_CONFIGURATION_INVALID", "Joint批次检查点选项仅支持JointTemporalField候选的非负整数。", 422)
        node["parameters"]["checkpoint_interval_batches"] = joint_interval
    temporal_interval = body.get("temporal_checkpoint_interval_batches")
    if temporal_interval is not None:
        from dsnnml.domain.model_graph import ModelGraph
        from dsnnml.domain.temporal_incremental import temporal_candidate_nodes

        try:
            if type(temporal_interval) is not int or temporal_interval < 0:
                raise ValueError("invalid temporal batch interval")
            temporal_candidate_nodes(ModelGraph.from_dict(recipe))
        except (ValueError, KeyError, TypeError) as exc:
            raise CandidateParentError("CANDIDATE_CONFIGURATION_INVALID", "同网格批次检查点选项仅支持固定POD/LSTM候选的非负整数。", 422) from exc
        node["parameters"]["checkpoint_interval_batches"] = temporal_interval
    interval = body.get("gnn_checkpoint_interval_batches")
    if interval is not None:
        if node["component"] != "GNNTopologyModel" or type(interval) is not int or interval < 0:
            raise CandidateParentError("CANDIDATE_CONFIGURATION_INVALID", "批次检查点选项仅支持固定POD/GNN候选的非负整数。", 422)
        node["parameters"]["checkpoint_interval_batches"] = interval
    node["parameters"].update(
        **{key: body[key] for key in ("epochs", "batch_size", "lr", "seed")},
        incremental={"parent_job_id": job_id, **hashes, "reason": body["reason"]},
    )
    if body.get("assessment") is not None:
        node["parameters"]["incremental"]["assessment"] = body["assessment"]
    if body.get("cnn_ewc") is not None:
        from dsnnml.domain.cnn_ewc import validate_cnn_ewc

        try:
            if (len(recipe["nodes"]) != 1 or node["component"] != "CNNFieldEncoder"
                    or body.get("cnn_transfer") is not None or body.get("assessment") is None
                    or (body.get("device") or order.get("device", "cpu")) != "cpu"):
                raise ValueError("EWC requires CPU same-architecture CNN and assessment")
            validate_cnn_ewc(body["cnn_ewc"], node["parameters"])
        except (ValueError, KeyError, TypeError) as exc:
            raise CandidateParentError("CNN_EWC_INVALID", "EWC需CPU同结构CNN、配对评估与有效父训练数据参数，不支持结构迁移。", 422) from exc
        node["parameters"]["incremental"]["ewc"] = copy.deepcopy(body["cnn_ewc"])
    if body.get("cnn_transfer") is not None:
        from dsnnml.domain.cnn_architecture import validate_cnn_definition
        from dsnnml.domain.cnn_transfer import CONTRACT

        try:
            if len(recipe["nodes"]) != 1 or node["component"] != "CNNFieldEncoder" or body.get("cnn_update_policy") is None:
                raise ValueError("CNN transfer needs a CNN parent and explicit update policy")
            transfer = body["cnn_transfer"]
            definition = validate_cnn_definition(transfer["target_definition"])
            node["parameters"].pop("channels", None)
            node["parameters"].pop("kernel_size", None)
            node["parameters"]["component_definition"] = definition
            node["parameters"]["incremental"]["transfer"] = {
                "contract": CONTRACT, "module_mapping": copy.deepcopy(transfer["module_mapping"]),
                "initialization": transfer["initialization"]}
        except (ValueError, KeyError, TypeError) as exc:
            raise CandidateParentError("CNN_TRANSFER_INVALID", "CNN结构继承请求无效；需完整已校验目标定义、显式映射和更新策略。", 422) from exc
    if body.get("cnn_update_policy") is not None:
        from dsnnml.domain.cnn_update import validate_cnn_update_policy

        try:
            if len(recipe["nodes"]) != 1 or node["component"] != "CNNFieldEncoder":
                raise ValueError("only standalone CNN supports update selection")
            policy = validate_cnn_update_policy(body["cnn_update_policy"], node["parameters"])
        except ValueError as exc:
            raise CandidateParentError("CANDIDATE_CONFIGURATION_INVALID", "CNN 更新策略无效：请选择实际存在的卷积块或回归头；其它算法不支持此字段。", 422) from exc
        node["parameters"]["incremental"]["update_policy"] = policy
    if "transfer" in node["parameters"]["incremental"]:
        from dsnnml.domain.cnn_transfer import validate_cnn_transfer

        try:
            validate_cnn_transfer(node["parameters"]["incremental"]["transfer"], node["parameters"], source_parameters)
        except (ValueError, TypeError, KeyError) as exc:
            raise CandidateParentError("CNN_TRANSFER_INVALID", "CNN模块映射不兼容：请检查局部结构、模块唯一性、目标更新范围及新BN统计策略。", 422) from exc
    if (node["component"] == "LSTMBlackbox"
            and {item["component"] for item in recipe["nodes"]} <= {"LSTMBlackbox", "PINNConstraint"}):
        from dsnnml.domain.lstm_incremental import validate_frozen_lstm_recipe
        from dsnnml.domain.model_graph import ModelGraph

        try:
            validate_frozen_lstm_recipe(ModelGraph.from_dict(order["recipe_snapshot"]), ModelGraph.from_dict(recipe))
        except (ValueError, TypeError, KeyError) as exc:
            raise CandidateParentError("CANDIDATE_CONFIGURATION_INVALID", "LSTM候选必须冻结父结构、物理节点与数据预处理，仅允许改变训练预算、种子和父引用。", 422) from exc
    return recipe
