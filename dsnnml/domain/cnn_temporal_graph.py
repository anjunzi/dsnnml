"""Strict frozen CNN-source -> LSTM recipe shared by preview and production."""

import copy
import re

from dsnnml.domain.cnn_temporal import temporal_parameters
from dsnnml.domain.cnn_temporal_training import training_parameters, training_parameters_schema
from dsnnml.domain.model_graph import ModelGraph

CONTRACT = "cnn-temporal-graph-v1"


def normalize_cnn_temporal_recipe(raw):
    """Strict raw validation before generic graph parsing can coerce fields."""
    nodes = raw.get("nodes", []) if isinstance(raw, dict) else []
    names = {n.get("component") for n in nodes if isinstance(n, dict) and isinstance(n.get("component"), str)}
    if {"CNNFieldEncoder", "LSTMBlackbox"} <= names:
        cnn = next(n for n in nodes if isinstance(n, dict) and n.get("component") == "CNNFieldEncoder")
        parameters = cnn.get("parameters")
        source_id = parameters.get("source_job_id") if isinstance(parameters, dict) else None
        return validate_cnn_temporal_graph(raw, source_job_id=source_id)
    return raw


def graph_contract():
    return {"contract": CONTRACT, "production_training_supported": True,
        "production_endpoint": "POST /production-orders", "supported_devices": ["cpu", "cuda:N"],
        "validation_endpoint": "POST /jobs/{job_id}/cnn-temporal-graph/validate",
        "description_zh": "冻结CNN特征在CPU提取，LSTM可用CPU或单卡CUDA，批次恢复仅CPU。预检不创建任务或授予发布资格，执行时重验来源和数据。",
        "nodes": {
            "CNNFieldEncoder": {"kind": "neural_network", "trainable": False,
                "input_ports": ["training_data"], "output_ports": ["features"],
                "parameters_schema": {"type": "object", "additionalProperties": False,
                    "required": ["source_job_id", "expected_source_identity"], "properties": {
                        "source_job_id": {"type": "string", "pattern": "^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$",
                                          "description_zh": "成功独立非HPO CNN任务ID，必须与路径job_id相同；不是组件定义ID。"},
                        "expected_source_identity": {"type": "string", "pattern": "^[0-9a-f]{64}$",
                            "description_zh": "先由来源预检取得的固定身份；重新读取来源后必须一致。"}}}},
            "LSTMBlackbox": {"kind": "neural_network", "trainable": True,
                "input_ports": ["features"], "output_ports": ["predictions"],
                "parameters_schema": training_parameters_schema()}},
        "edge": {"source_component": "CNNFieldEncoder", "source_port": "features",
                 "target_component": "LSTMBlackbox", "target_port": "features"},
        "output_component": "LSTMBlackbox", "training_mode": "staged",
        "metadata_fields": {
            "cnn_temporal_data": {"description_zh": "完整物理轴与时序窗口参数，范围与capabilities/cnn-temporal.parameters_schema相同。"},
            "cnn_temporal_execution": {"description_zh": "冻结特征提取/物理模型评估批量，不是训练batch_size。",
                "type": "object", "additionalProperties": False, "properties": {
                    "extraction_batch_size": {"type": "integer", "minimum": 1, "maximum": 256, "default": 16,
                                              "description_zh": "冻结CNN逐帧特征提取批量，改变它会改变阶段身份。"},
                    "evaluation_batch_size": {"type": "integer", "minimum": 1, "maximum": 256, "default": 16,
                                              "description_zh": "完整物理模型评估窗口批量；不参与训练选优。"}}}}}


def validate_cnn_temporal_graph(raw, *, source_job_id):
    """Reject coercions/unknown fields before generic graph parsing; own result."""
    required = {"graph_id", "name", "nodes", "edges", "output_node", "training_mode", "metadata"}
    if (not isinstance(raw, dict) or required - set(raw) or set(raw) - required - {"schema_version"}
            or raw.get("schema_version", "1.0") != "1.0" or raw.get("training_mode") != "staged"):
        raise ValueError("CNN temporal requires a complete staged graph snapshot")
    result = copy.deepcopy(raw)
    for field in ("graph_id", "name", "output_node"):
        value = result[field]
        if not isinstance(value, str) or not value or value != value.strip():
            raise ValueError("invalid graph " + field)
    nodes = result["nodes"]
    if not isinstance(nodes, list) or len(nodes) != 2:
        raise ValueError("CNN temporal requires exactly two nodes")
    contracts = graph_contract()["nodes"]
    by_component = {}
    for node in nodes:
        if isinstance(node, dict) and node.get("metadata") == {}:
            node.pop("metadata")
        if not isinstance(node, dict) or set(node) != {"node_id", "component", "kind", "trainable", "input_ports", "output_ports", "parameters"}:
            raise ValueError("invalid CNN temporal node fields")
        name = node["component"]
        if not isinstance(name, str) or name not in contracts or name in by_component:
            raise ValueError("CNN temporal requires one CNN source and one LSTM")
        if not isinstance(node["node_id"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", node["node_id"]):
            raise ValueError("invalid CNN temporal node id")
        expected = contracts[name]
        if (type(node["trainable"]) is not bool or any(node[key] != expected[key] for key in
                ("kind", "trainable", "input_ports", "output_ports"))):
            raise ValueError("invalid frozen CNN or trainable LSTM node ports/role")
        by_component[name] = node
    cnn, lstm = by_component["CNNFieldEncoder"], by_component["LSTMBlackbox"]
    source = cnn["parameters"]
    if (not isinstance(source, dict) or set(source) != {"source_job_id", "expected_source_identity"}
            or not isinstance(source["source_job_id"], str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", source["source_job_id"])
            or source["source_job_id"] != source_job_id
            or not isinstance(source["expected_source_identity"], str)
            or not re.fullmatch("[0-9a-f]{64}", source["expected_source_identity"])):
        raise ValueError("CNN temporal graph requires the explicit matching pinned source")
    lstm["parameters"] = training_parameters(lstm["parameters"])
    expected_edge = {"source_node": cnn["node_id"], "source_port": "features",
                     "target_node": lstm["node_id"], "target_port": "features"}
    if result["edges"] != [expected_edge] or result["output_node"] != lstm["node_id"]:
        raise ValueError("CNN temporal requires only CNN.features -> LSTM.features, with LSTM output")
    metadata = result["metadata"]
    if (not isinstance(metadata, dict) or "cnn_temporal_data" not in metadata
            or set(metadata) - {"cnn_temporal_data", "cnn_temporal_execution"}):
        raise ValueError("invalid CNN temporal graph metadata")
    metadata["cnn_temporal_data"] = temporal_parameters(metadata["cnn_temporal_data"])
    options = metadata.setdefault("cnn_temporal_execution", {})
    if not isinstance(options, dict) or set(options) - {"extraction_batch_size", "evaluation_batch_size"}:
        raise ValueError("invalid CNN temporal execution options")
    for name in ("extraction_batch_size", "evaluation_batch_size"):
        options.setdefault(name, 16)
        if type(options[name]) is not int or not 1 <= options[name] <= 256:
            raise ValueError("invalid " + name)
    ModelGraph.from_dict(result)  # Retain generic unique IDs, cycles and sink checks.
    result["schema_version"] = "1.0"
    # Canonical node order; equivalent caller ordering has the same identity.
    result["nodes"] = [cnn, lstm]
    return result
