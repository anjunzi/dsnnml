"""One disposable CPU Adam update; only inside the timed import worker."""

import hashlib
import io
import zipfile
from pathlib import Path

from dsnnml.training.onnx_cnn_equivalence import probe_plan, verify_initial_equivalence
from dsnnml.training.onnx_cnn_mapping import _digest, map_cnn_weights, mapped_state_digest
from dsnnml.training.onnx_import import OnnxImportError
from dsnnml.training.onnx_probe_data import MAX_PROBE_DATA_BYTES, verify_probe_bytes


def run_training_probe(raw, target, dataset_bytes, request, scratch, *, normalization_wrapper=False,
                       flattened_input=False):
    """Validate initial equivalence, make one update, then discard all updates.

    Returns JSON evidence only, never tensors, optimizer state or a parent.
    Training data is already snapshotted and remains identity-bound throughout.
    """
    import numpy as np
    import torch

    from dsnnml.models.cnn_designed import build_cnn_model
    from dsnnml.training.cnn_data import CnnDatasetError, open_cnn_dataset

    dataset_hash = verify_probe_bytes(dataset_bytes, request, target)
    try:
        with zipfile.ZipFile(io.BytesIO(dataset_bytes)) as archive:
            entries = archive.infolist()
            if len(entries) != 6 or sum(e.file_size for e in entries) > MAX_PROBE_DATA_BYTES:
                raise OnnxImportError("ONNX_PROBE_DATA_INVALID", "探针NPZ须为既有六数组合同且展开总量不超过32MiB。")
    except zipfile.BadZipFile as exc:
        raise OnnxImportError("ONNX_PROBE_DATA_INVALID", "探针数据不是有效NPZ。") from exc
    mapping, equivalence = verify_initial_equivalence(raw, target, normalization_wrapper=normalization_wrapper,
                                                     flattened_input=flattened_input)
    # The one backward/update uses two rows even for a fixed-batch-1 source.
    # Apply the existing conservative two-row allocation/work check separately.
    training_plan = probe_plan(mapping["target"], ["batch"])
    repeated, initial_state = map_cnn_weights(raw, target, normalization_wrapper=normalization_wrapper,
                                             flattened_input=flattened_input)
    if repeated != mapping:
        raise OnnxImportError("ONNX_MAPPING_CHANGED", "训练探针前映射身份变化。")
    # Parent owns this temporary directory, including cleanup after child timeout.
    data_path = Path(scratch) / "probe-training.npz"
    data_path.write_bytes(dataset_bytes)
    try:
        with open_cnn_dataset(data_path, mapping["target"], workspace=Path(scratch)) as data:
            x = np.array(data.train_grids[:2], dtype=np.float32, copy=True)
            y = np.array(data.train_targets[:2], dtype=np.float32, copy=True)
    except (CnnDatasetError, ValueError, OSError) as exc:
        raise OnnxImportError("ONNX_PROBE_DATA_INVALID", "探针数据内容与CNN网格合同不一致。") from exc
    initial_hash = mapping["mapped_state_sha256"]
    with torch.random.fork_rng(devices=[]):
        inputs, labels = torch.from_numpy(x), torch.from_numpy(y)
        if normalization_wrapper:
            stats = mapping["normalization"]
            broadcast = (1, x.shape[1], *([1] * (x.ndim - 2)))
            input_mean = torch.tensor(stats["input_mean"], dtype=torch.float32).reshape(broadcast)
            input_scale = torch.tensor(stats["input_scale"], dtype=torch.float32).reshape(broadcast)
            output_mean = torch.tensor(stats["output_mean"], dtype=torch.float32)
            output_scale = torch.tensor(stats["output_scale"], dtype=torch.float32)
            inputs = (inputs - input_mean) / input_scale
            labels = (labels - output_mean) / output_scale
            if not torch.isfinite(inputs).all() or not torch.isfinite(labels).all():
                raise OnnxImportError("ONNX_PROBE_NONFINITE", "源固定统计变换后的探针数据不是有限值。")
        model = build_cnn_model(mapping["target"])
        model.load_state_dict(initial_state, strict=True)
        if mapped_state_digest(model.state_dict()) != initial_hash:
            raise OnnxImportError("ONNX_MAPPING_CHANGED", "探针初始权重装载失败。")
        parameters_before = mapped_state_digest(dict(model.named_parameters()))
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(inputs)
        # Fixed source statistics only; never infer the source training objective.
        loss = torch.mean((prediction - labels) ** 2)
        physical = prediction * output_scale + output_mean if normalization_wrapper else prediction
        if not torch.isfinite(physical).all() or not torch.isfinite(prediction).all() or not torch.isfinite(loss):
            raise OnnxImportError("ONNX_PROBE_NONFINITE", "探针前向或MSE不是有限值。")
        loss.backward()
        gradients = [p.grad for p in model.parameters()]
        if not gradients or any(g is None or not torch.isfinite(g).all() for g in gradients):
            raise OnnxImportError("ONNX_PROBE_GRADIENT_INVALID", "探针梯度缺失或包含非有限值。")
        max_gradient = max(float(g.detach().abs().max()) for g in gradients)
        loss_before = float(loss.detach())
        optimizer.step()
        state = model.state_dict()
        moments = [value for entry in optimizer.state.values() for value in entry.values() if torch.is_tensor(value)]
        if any(not torch.isfinite(t).all() for t in [*state.values(), *moments]):
            raise OnnxImportError("ONNX_PROBE_NONFINITE", "探针更新后权重或优化器状态不是有限值。")
        if mapped_state_digest(dict(model.named_parameters())) == parameters_before:
            raise OnnxImportError("ONNX_PROBE_UPDATE_NOT_OBSERVED", "探针未观察到参数变化，结果不充分；不等于模型不可训练。")
        updated_hash = mapped_state_digest(state)
        model.eval()
        with torch.no_grad():
            after_prediction = model(inputs)
            loss_after = torch.mean((after_prediction - labels) ** 2)
            physical = after_prediction * output_scale + output_mean if normalization_wrapper else after_prediction
        if not torch.isfinite(physical).all() or not torch.isfinite(after_prediction).all() or not torch.isfinite(loss_after):
            raise OnnxImportError("ONNX_PROBE_NONFINITE", "探针更新后输出或MSE不是有限值。")
        loss_after = float(loss_after)
        # No training objects escape; don't just restore mutated probe weights.
        del model, optimizer, state, moments, gradients, prediction, after_prediction, physical, loss
        if mapped_state_digest(initial_state) != initial_hash:
            raise OnnxImportError("ONNX_MAPPING_CHANGED", "探针污染了初始映射状态。")
        fresh = build_cnn_model(mapping["target"])
        fresh.load_state_dict(initial_state, strict=True)
        restored_hash = mapped_state_digest(fresh.state_dict())
        del fresh, initial_state
        if restored_hash != initial_hash:
            raise OnnxImportError("ONNX_MAPPING_CHANGED", "丢弃探针后无法重建原始映射状态。")
    evidence = {"contract": "onnx-cnn-training-probe-v1", "source_sha256": mapping["source_sha256"],
        "mapping_sha256": mapping["mapping_sha256"], "equivalence_sha256": equivalence["equivalence_sha256"],
        "initial_state_sha256": initial_hash, "probe_updated_state_sha256": updated_hash,
        "restored_initial_state_sha256": restored_hash, "dataset_sha256": dataset_hash,
        "probe_request_sha256": _digest(request), "split": "train", "row_indices": [0, 1],
        "input_sha256": hashlib.sha256(x.tobytes()).hexdigest(), "target_sha256": hashlib.sha256(y.tobytes()).hexdigest(),
        "steps": 1, "batch_size": 2, "optimizer": "Adam", "lr": .001,
        "resource_plan": training_plan,
        "normalization": "identity_preserve_source_semantics", "loss": "raw_output_mse",
        "loss_before_train_mode": loss_before, "loss_after_eval_mode": loss_after,
        "max_abs_gradient": max_gradient,
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if normalization_wrapper:
        evidence.update(contract="onnx-cnn-normalized-training-probe-v1", normalization="fixed_source_constants",
                        normalization_sha256=_digest(mapping["normalization"]), loss="source_normalized_output_mse")
    if flattened_input:
        # Only the source ONNX interface is flat. CNN data and training stay grid-shaped.
        evidence.update(contract="onnx-cnn-flat-normalized-training-probe-v1",
                        input_layout=mapping["input_layout"], input_layout_sha256=_digest(mapping["input_layout"]))
    return mapping, equivalence, {**evidence, "training_probe_sha256": _digest(evidence),
        "training_probe_status": "passed", "probe_updates_discarded": True, "training_ready": False,
        "pending_checks": ["data_semantics", "initial_artifact_publication", "training_admission"],
        "description_zh": "仅一次CPU训练探针；已丢弃更新并重建初始状态，不证明收敛、泛化或正式训练获准。"}
