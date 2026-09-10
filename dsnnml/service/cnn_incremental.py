"""Load only a pinned service-owned CNN snapshot; never modify its parent Run."""

import hashlib
import io
import json
import zipfile

from dsnnml.domain.incremental import validate_incremental


def load_parent(context, parameters, model, dataset_sha256):
    import torch

    spec = parameters["incremental"]
    validate_incremental(spec)
    root = context.runtime.local_workspace()
    parent = root.parent / spec["parent_job_id"]
    if parent.resolve() != parent or parent == root or parent.parent != root.parent:
        raise ValueError("incremental parent must be a different service-owned Run")
    status = json.loads((parent / "status.json").read_text(encoding="utf-8"))
    if status.get("job_id") != spec["parent_job_id"] or status.get("status") != "succeeded":
        raise ValueError("incremental parent must be succeeded")
    checkpoint = parent / "cnn/cnn_field.pt"
    model_path = parent / "onnx/blackbox_step.onnx"
    for path in (checkpoint, model_path):
        if path.resolve() != path or not path.is_file() or path.stat().st_size > 128 * 1024 * 1024:
            raise ValueError("incremental parent artifact is outside the supported bounds")
    if hashlib.sha256(model_path.read_bytes()).hexdigest() != spec["model_sha256"]:
        raise ValueError("incremental parent model checksum mismatch")
    raw = checkpoint.read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["checkpoint_sha256"]:
        raise ValueError("incremental parent checkpoint checksum mismatch")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if sum(v.file_size for v in archive.infolist()) > 128 * 1024 * 1024:
            raise ValueError("incremental parent expanded checkpoint is too large")
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if (payload.get("schema_version") != "1.0" or payload.get("kind") != "inference_snapshot"
            or payload.get("component") != "CNNFieldEncoder"):
        raise ValueError("incremental parent is not a CNN inference snapshot")
    if payload.get("dataset_sha256") == dataset_sha256:
        raise ValueError("incremental candidates require a new dataset artifact")
    for name in ("input_variables", "output_variables", "grid_height", "grid_width", "channels", "kernel_size"):
        if payload["parameters"].get(name) != parameters[name]:
            raise ValueError("incremental architecture or physical axis mismatch: " + name)
    expected = model.state_dict()
    state = payload["state_dict"]
    if set(state) != set(expected) or any(not isinstance(v, torch.Tensor) or v.dtype != expected[k].dtype
            or v.shape != expected[k].shape or not torch.isfinite(v).all() for k, v in state.items()):
        raise ValueError("invalid incremental parent tensor state")
    for name, value in state.items():
        if name.endswith("running_var") and (value < 0).any():
            raise ValueError("invalid parent normalization variance")
        if name.endswith("num_batches_tracked"):
            value.zero_()  # New optimization attempt; fixed BN momentum retains the running moments.
    model.load_state_dict(state)
    values = []
    dimensions = {"input_mean": len(parameters["input_variables"]), "input_scale": len(parameters["input_variables"]),
                  "output_mean": len(parameters["output_variables"]), "output_scale": len(parameters["output_variables"])}
    for name, width in dimensions.items():
        value = payload[name]
        if (not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or value.shape != (width,)
                or not torch.isfinite(value).all() or (name.endswith("scale") and not (value > 0).all())):
            raise ValueError("invalid inherited normalization: " + name)
        values.append(value)
    return tuple(values), {**spec, "status": "candidate_pending_approval", "auto_publish": False,
        "parent_dataset_sha256": payload["dataset_sha256"], "candidate_dataset_sha256": dataset_sha256,
        "normalization": "frozen_parent_training_statistics", "optimizer": "new_Adam",
        "catastrophic_forgetting_evaluated": False}
