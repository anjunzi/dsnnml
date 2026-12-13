"""Bounded CNN/LSTM order and retry gates; never load weights or start training."""

from dsnnml.domain.artifacts import ArtifactBindingSet
from dsnnml.domain.cnn_temporal_graph import normalize_cnn_temporal_recipe
from dsnnml.domain.execution import ExecutionShape
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.service.checkpoint_integrity import (
    checkpoint_identity,
    inspect_checkpoint,
    read_manifest,
)


def validate_cnn_temporal_order(profile, order, device, options):
    if profile.shape is not ExecutionShape.CNN_TEMPORAL:
        return
    from dsnnml.service.compute_device import is_resolved_training_device

    if not is_resolved_training_device(device) or any(options.values()):
        raise ValueError("CNN→LSTM要求明确设备；请显式关闭onnx_simplify和fmu_readiness_check")
    if order.get("requested_delivery_format", "onnx") != "onnx":
        raise ValueError("CNN→LSTM仅支持ONNX交付")
    raw = normalize_cnn_temporal_recipe(order["recipe_snapshot"])
    if device != "cpu" and raw["nodes"][1]["parameters"].get("checkpoint_interval_batches"):
        raise ValueError("CNN→LSTM CUDA只支持完整轮恢复，不支持批次检查点")
    graph = ModelGraph.from_dict(raw)
    bindings = ArtifactBindingSet.from_raw(graph, order.get("data_bindings") or {})
    if set(bindings.bindings) != {raw["nodes"][0]["node_id"] + ".training_data"}:
        raise ValueError("CNN→LSTM要求唯一CNN.training_data数据绑定")


def require_cnn_temporal_retry_checkpoint(workspace, *, training=None):
    """File eligibility only; worker still verifies recipe/data and tensor state."""
    root = workspace / "cnn_temporal_training"
    stem, _ = checkpoint_identity("LSTMBlackbox", "cnn_temporal_lstm", "")
    manifest, status = read_manifest(root / (stem + "-resume.json"))
    if manifest is None:
        raise ValueError("CNN→LSTM无可用恢复点：" + status)
    from dsnnml.domain.cnn_temporal_training import training_parameters

    options = training_parameters(training or {})
    epoch, batches = manifest.get("completed_epoch"), manifest.get("completed_batches")
    if type(epoch) is not int or epoch < 0 or (training is not None and epoch > options["epochs"]):
        raise ValueError("CNN→LSTM恢复点轮数无效")
    if options["checkpoint_interval_batches"]:
        if (type(batches) is not int or batches < 0 or (epoch == 0 and batches == 0)
                or (epoch == options["epochs"] and batches != 0)):
            raise ValueError("CNN→LSTM完整批次恢复点计数无效")
    elif epoch == 0 or batches is not None:
        raise ValueError("CNN→LSTM完整轮恢复点不能包含批次进度")
    fingerprint = manifest.get("execution_fingerprint")
    import re
    if not isinstance(fingerprint, str) or re.fullmatch("[0-9a-f]{64}", fingerprint) is None:
        raise ValueError("CNN→LSTM恢复点身份无效")
    budget = 128 * 1024 * 1024 + 1
    def consume(amount):
        nonlocal budget
        budget -= amount
        if budget < 0:
            raise ValueError("checkpoint read budget exceeded")
    path, _, status = inspect_checkpoint(root, "LSTMBlackbox", "cnn_temporal_lstm", fingerprint, consume=consume)
    if path is None:
        raise ValueError("CNN→LSTM恢复点文件未通过校验：" + status)
