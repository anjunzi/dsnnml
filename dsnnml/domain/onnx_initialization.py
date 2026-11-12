"""Pure import-initialization planning; not production training admission."""

import copy
import hashlib
import json
import re

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cnn_architecture import validate_cnn_design_parameters
from dsnnml.domain.cnn_geometry import AXIS_FIELDS, spatial_dimension, spatial_shape
from dsnnml.domain.execution import ExecutionShape

CONTRACT = "onnx-cnn-initialization-v1"
NORMALIZED_CONTRACT = "onnx-cnn-normalized-initialization-v1"
FLAT_NORMALIZED_CONTRACT = "onnx-cnn-flat-normalized-initialization-v1"
POLICY = "import_onnx"


def validate_import_training_data(plan, raw):
    """Check declared channel/target order; physical semantics remain caller-owned."""
    artifact = ArtifactRef.from_value(raw)
    if (artifact.kind != "dataset" or artifact.format != "npz" or not artifact.version.strip()
            or re.fullmatch(r"sha256:[0-9a-f]{64}", artifact.checksum) is None
            or artifact.metadata.get("contract_id") != "grid-supervised-v1"
            or artifact.metadata.get("input_variables") != plan["target"]["input_variables"]
            or artifact.metadata.get("target_variables") != plan["target"]["output_variables"]):
        raise ValueError("导入训练数据必须固定版本/SHA256/NPZ合同及与源模型一致的有序输入输出变量。")
    return artifact


def import_initialization_supported(profile):
    """Graph eligibility only, never source integrity or training permission."""
    if profile is None or profile.shape is not ExecutionShape.GRID_REGRESSION or len(profile.graph.nodes) != 1:
        return False
    node = profile.graph.nodes[0]
    if node.component != "CNNFieldEncoder" or {"incremental", "hpo"} & set(node.parameters):
        return False
    try:
        definition = validate_cnn_design_parameters(node.parameters)
        return definition is not None and definition["architecture"]["head"]["dropout"] == 0
    except (ValueError, KeyError, TypeError):
        return False


def plan_import_initialization(profile, order):
    """Validate a proposed immutable order/source association, with no file I/O.

    The returned digest is an identity, not authorization. A service must pin a
    trusted artifact, verify its bytes in isolation, and enforce execution gates.
    """
    if order.get("initialization_policy") != POLICY:
        raise ValueError("ONNX初始化规划必须显式使用import_onnx，不得伪装为fresh或续训。")
    order_id = order.get("order_id")
    if not isinstance(order_id, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", order_id) is None:
        raise ValueError("ONNX初始化必须绑定有效的非空生产单ID。")
    if order.get("device") != "cpu":
        raise ValueError("ONNX初始化首版仅规划显式CPU训练。")
    if profile.shape is not ExecutionShape.GRID_REGRESSION or len(profile.graph.nodes) != 1:
        raise ValueError("ONNX初始化仅支持独立CNN，不支持组合或其它组件。")
    node = profile.graph.nodes[0]
    if node.component != "CNNFieldEncoder" or {"incremental", "hpo"} & set(node.parameters):
        raise ValueError("ONNX初始化不可与父模型incremental或HPO混用。")
    definition = validate_cnn_design_parameters(node.parameters)
    if definition is None or definition["architecture"]["head"]["dropout"] != 0:
        raise ValueError("ONNX初始化需要固定受控CNN定义且dropout=0。")
    spatial_shape(node.parameters)
    fields = ("input_variables", "output_variables", *AXIS_FIELDS[spatial_dimension(node.parameters)])
    target = {key: copy.deepcopy(node.parameters[key]) for key in fields}
    target["component_definition"] = copy.deepcopy(definition)
    source = order.get("initialization_source")
    if (not isinstance(source, dict) or set(source) != {"contract", "node_id", "normalization", "artifact"}
            or source["node_id"] != node.node_id
            or (source["contract"], source["normalization"]) not in (
                (CONTRACT, "identity_preserve_source_semantics"), (NORMALIZED_CONTRACT, "fixed_source_constants"),
                (FLAT_NORMALIZED_CONTRACT, "fixed_source_constants"))):
        raise ValueError("初始化来源必须绑定合同、CNN节点、原始归一化语义及不可变制品。")
    artifact = ArtifactRef.from_value(source["artifact"])
    if (artifact.kind != "model_initialization" or artifact.format != "zip"
            or not artifact.version.strip() or not artifact.uri
            or re.fullmatch(r"sha256:[0-9a-f]{64}", artifact.checksum) is None
            or artifact.metadata != {"contract_id": source["contract"]}):
        raise ValueError("初始化制品需要model_initialization/zip、版本、SHA256和精确合同声明。")
    canonical_source = copy.deepcopy(source)
    canonical_source["artifact"] = artifact.to_dict()
    identity = {"contract": "onnx-order-initialization-v1", "order_id": order_id,
                "source": canonical_source, "target": target}
    if source["contract"] == NORMALIZED_CONTRACT:
        identity["contract"] = "onnx-order-normalized-initialization-v1"
    if source["contract"] == FLAT_NORMALIZED_CONTRACT:
        identity["contract"] = "onnx-order-flat-normalized-initialization-v1"
    encoded = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {**identity, "initialization_sha256": hashlib.sha256(encoded).hexdigest(),
            "training_ready": False, "resume_supported": False,
            "pending_checks": ["trusted_source_binding", "isolated_artifact_validation", "training_admission"]}
