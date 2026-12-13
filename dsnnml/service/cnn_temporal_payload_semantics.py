"""Read-only complete payload observation inside the supervised semantic child.

Reuse recovery validation, never its trainer, checkpoint store or callbacks.
This is a same-runtime observation, not permission to resume or remove files.
"""

import hashlib
import json
from types import SimpleNamespace


def inspect_payloads(root, order, graph, stage, pins, *, device="cpu"):
    import torch

    from dsnnml.domain.cnn_temporal_training import resolved_training_parameters, training_structure
    from dsnnml.models.cnn_temporal import FrozenCNNLSTM
    from dsnnml.service.candidate_parent import _read_file
    from dsnnml.service.checkpoint_integrity import checkpoint_identity
    from dsnnml.service.cnn_temporal_delivery import _model_identity
    from dsnnml.service.cnn_temporal_observation import observation_context
    from dsnnml.service.cnn_temporal_source import _hash
    from dsnnml.service.cnn_temporal_training import _load
    from dsnnml.service.parent_snapshot import MAX_SNAPSHOT_BYTES, decode_snapshot_bytes
    from dsnnml.training.cnn_temporal_training import _validate_resume

    def read(name, limit=MAX_SNAPSHOT_BYTES):
        matches = [p for p in pins if p["relative_path"] == name]
        if len(matches) != 1:
            raise ValueError("missing or ambiguous payload pin")
        pin = matches[0]
        raw = _read_file(root / name, limit, missing_code="PARENT_ARTIFACT_MISSING")
        if len(raw) != pin["size_bytes"] or hashlib.sha256(raw).hexdigest() != pin["sha256"]:
            raise ValueError("payload changed after file observation")
        return raw

    budget = resolved_training_parameters(graph["nodes"][1]["parameters"])
    interval = budget["checkpoint_interval_batches"]
    fresh = order["order_id"] if order.get("initialization_policy") == "fresh" else None
    context = observation_context(stage, budget, fresh_order_id=fresh, checkpoint_interval_batches=interval)
    if device != "cpu":
        from dsnnml.service.compute_device import is_resolved_training_device

        if not is_resolved_training_device(device) or interval:
            raise ValueError("invalid observed CNN temporal training device or interval")
        context["training_device"] = device
    fingerprint = _hash(context)
    checkpoint_root = root / "cnn_temporal_training"
    stem, _ = checkpoint_identity("LSTMBlackbox", "cnn_temporal_lstm", fingerprint)
    pointer = checkpoint_root / (stem + "-resume.json")
    pointer_raw = _read_file(pointer, 64 * 1024, missing_code="PARENT_ARTIFACT_MISSING")
    manifest = json.loads(pointer_raw)
    checkpoint_name = "cnn_temporal_training/" + manifest["checkpoint_file"]
    # Resolve through the observed file inventory, never an uploaded path. The
    # existing envelope reader additionally validates generation/identity/size.
    read(checkpoint_name)
    # RunCheckpointStore.__init__ creates directories; a read-only descriptor
    # supplies the three identity attributes consumed by the existing reader.
    identity = SimpleNamespace(component="LSTMBlackbox", node_id="cnn_temporal_lstm",
                               execution_fingerprint=fingerprint)
    payload = _load(identity, checkpoint_root, batch_interval=interval)
    if (payload.get("completed_epoch") != budget["epochs"]
            or payload.get("completed_batches", 0) != 0):
        raise ValueError("successful Run requires its completed training state")

    # Preserve the caller's RNG as well as all on-disk files. No optimizer
    # load/step, feature extraction, model forward, callbacks or global index.
    with torch.random.fork_rng(devices=[]):
        mean, scale = (torch.tensor(stage.descriptor[key], dtype=torch.float32)
                       for key in ("target_mean", "target_scale"))
        model = FrozenCNNLSTM(stage.encoder, stage.data.parameters["sequence_length"],
                              mean, scale, **training_structure(budget))
        optimizer = torch.optim.Adam(model.network.parameters(), lr=budget["lr"])
        _validate_resume(payload, model, optimizer, context, len(stage.data.target_indices["train"]),
                         lambda point: None, batch_interval=interval, observation=True)
        selected = payload["best_state_dict"]
        native = decode_snapshot_bytes(read("cnn_temporal/model.pt"))
        expected = {"contract": "cnn-temporal-inference-v1", "resume_supported": False,
                    "source_required_for_native_reconstruction": True,
                    "training_context": context, "source": stage.descriptor,
                    "best_epoch": payload["best_epoch"]}
        if (not isinstance(native, dict) or set(native) != set(expected) | {"model_identity", "state_dict"}
                or _hash({key: native[key] for key in expected}) != _hash(expected)):
            raise ValueError("inference snapshot identity/configuration differs from checkpoint")
        state = native["state_dict"]
        if not isinstance(state, dict) or set(state) != set(selected):
            raise ValueError("inference snapshot model keys differ from selection")
        for key, value in selected.items():
            actual = state[key]
            if (not isinstance(actual, torch.Tensor) or actual.device.type != "cpu"
                    or actual.layout != torch.strided or actual.dtype != value.dtype
                    or actual.shape != value.shape or not torch.equal(actual, value)):
                raise ValueError("inference snapshot differs from validated best weights")
        model.load_state_dict(selected, strict=True)
        model_identity = _model_identity(model, context, payload["best_epoch"])
        if native["model_identity"] != model_identity:
            raise ValueError("selected model identity mismatch")

    # Pin selected weights to published delivery evidence and training history.
    # Metrics/ONNX predictions are not recomputed by this endpoint.
    report = json.loads(read("cnn_temporal/report.json", 2 * 1024 * 1024))
    card = json.loads(read("cnn_temporal/delivery_card.json", 2 * 1024 * 1024))
    if (report["model_identity"] != model_identity or card["model_identity"] != model_identity
            or _hash(report["training_context"]) != _hash(context)
            or _hash(card["training_parameters"]) != _hash(budget)):
        raise ValueError("delivery model/context differs from validated checkpoint")
    for record in (report, card):
        training = record["training"]
        if (training["device"] != device or training["feature_device"] != "cpu"
                or _hash(training["history"]) != _hash(payload["history"])
                or type(training["best_epoch"]) is not int or training["best_epoch"] != payload["best_epoch"]
                or training["checkpoint_interval_batches"] != interval
                or training["selection"] != "minimum_validation_standardized_mse"
                or training["test_used_for_selection"] is not False):
            raise ValueError("delivery training selection differs from checkpoint")
    normalization = {"embedded_in_onnx": True,
                     "input_mean": model.encoder.input_mean.flatten().tolist(),
                     "input_scale": model.encoder.input_scale.flatten().tolist(),
                     "target_mean": model.network.output_mean.flatten().tolist(),
                     "target_scale": model.network.output_std.flatten().tolist()}
    if _hash(card["normalization"]) != _hash(normalization):
        raise ValueError("delivery normalization differs from validated model buffers")
    stages = [json.loads(read(pin["relative_path"], 2 * 1024 * 1024)) for pin in pins
              if pin["relative_path"].startswith("stages/") and pin["relative_path"].endswith(".json")]
    stages = [value for value in stages if value["node_id"] == graph["nodes"][1]["node_id"]]
    if len(stages) != 1:
        raise ValueError("missing or ambiguous LSTM model stage")
    output = stages[0]["output_artifacts"]["predictions"]
    model_pin = next(pin for pin in pins if pin["relative_path"] == "onnx/blackbox_step.onnx")
    if (output["metadata"]["model_identity"] != model_identity
            or output["metadata"]["execution_shape"] != "cnn_temporal_v1"
            or output["uri"] != (root / "onnx/blackbox_step.onnx").as_uri()
            or output["checksum"] != "sha256:" + model_pin["sha256"]
            or output["kind"] != "model" or output["format"] != "onnx"
            or stages[0]["outputs"]["summary"]["model_identity"] != model_identity):
        raise ValueError("registered prediction reference differs from selected model delivery")
    if (_read_file(pointer, 64 * 1024, missing_code="PARENT_ARTIFACT_MISSING") != pointer_raw):
        raise ValueError("checkpoint pointer changed while validating")
    read(checkpoint_name)
    return model_identity
