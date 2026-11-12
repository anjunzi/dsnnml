"""Internal completed-candidate observation, not recovery authorization.

No training or publication. Call in an isolated worker before exposing this
inspection to HTTP; cooperative checks do not bound native Torch execution.
"""

import hashlib
import io
import math
import zipfile
from pathlib import Path

from dsnnml.service.anomaly_execution import (
    _parameters,
    _training_fingerprint,
    _validate_epoch_state,
    build_anomaly_model_config,
)
from dsnnml.service.anomaly_search_evidence import trial_checkpoint, validate_trial_record
from dsnnml.service.anomaly_search_plan import _context
from dsnnml.service.anomaly_search_recovery_plan import _dataset_digest
from dsnnml.service.cnn_search_evidence import _regular_file
from dsnnml.training.anomaly_data import open_anomaly_search_dataset


def inspect_completed_candidate(context, root, number, parameters, record, dataset_sha256, *, check):
    """Context must carry the independently derived candidate fingerprint."""
    validate_trial_record(record, number, parameters)
    return _inspect_candidate(context, root, number, parameters, record, dataset_sha256, check=check)


def inspect_active_candidate(context, root, number, parameters, dataset_sha256, *, check):
    """Require real recoverable state; missing state never means restart safely."""
    return _inspect_candidate(context, root, number, parameters, None, dataset_sha256, check=check)


def _inspect_candidate(context, root, number, parameters, record, dataset_sha256, *, check):
    import numpy as np
    import torch

    from dsnnml.models.transformer_anomaly import TransformerAnomalyDetector

    if context.component != "TransformerAnomalyDetector" or context.runtime.device != "cpu":
        raise ValueError("Transformer numerical inspection requires CPU candidate context")
    root = Path(root)
    check()
    snapshot = trial_checkpoint(root, number, context, parameters,
        expected=record["checkpoint"] if record is not None else None, require_completed=record is not None)
    manifest = snapshot["manifest"]
    checkpoint = _regular_file(root / snapshot["path"]).parent / manifest["checkpoint_file"]
    with _regular_file(checkpoint).open("rb") as stream:
        raw = stream.read(manifest["size_bytes"] + 1)
    check()
    if len(raw) != manifest["size_bytes"] or hashlib.sha256(raw).hexdigest() != manifest["sha256"]:
        raise ValueError("Transformer numerical checkpoint bytes changed")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = archive.infolist()
        if len(entries) > 4096 or sum(e.file_size for e in entries) > 1024 * 1024 * 1024:
            raise ValueError("Transformer numerical checkpoint archive exceeds bounds")
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    check()
    resolved = _parameters(_context(context, parameters))
    if "incremental" in resolved:
        raise ValueError("incremental Transformer search inspection is unsupported")
    data_path = root / "dataset.npz"
    if _dataset_digest(data_path, check) != dataset_sha256:
        raise ValueError("Transformer numerical dataset digest differs")
    fingerprint, actual_sha = _training_fingerprint(context, data_path, resolved)
    if (not isinstance(payload, dict) or any(payload.get(key) != manifest.get(key) for key in (
            "schema_version", "kind", "component", "node_id", "execution_fingerprint", "completed_epoch"))
            or payload.get("training_fingerprint") != fingerprint or actual_sha != dataset_sha256
            or payload.get("dataset_sha256") != dataset_sha256
            or payload.get("completed_batches", 0) != manifest.get("completed_batches", 0)
            or payload.get("training_device_type") != "cpu" or payload.get("training_device_index") is not None):
        raise ValueError("Transformer numerical checkpoint identity differs")
    with torch.random.fork_rng(devices=[]), open_anomaly_search_dataset(
            data_path, resolved, cancellation_check=check) as data:
        mean, scale = [torch.from_numpy(v) for v in data.training_statistics(
            batch_size=resolved["batch_size"], cancellation_check=check)]
        model = TransformerAnomalyDetector(build_anomaly_model_config(resolved)).cpu()
        optimizer = torch.optim.Adam(model.parameters(), lr=resolved["lr"])
        epoch, _ = _validate_epoch_state(payload, model, optimizer, mean, scale, resolved, len(data.train_windows))
        completed = epoch == resolved["epochs"]
        if record is not None and not completed:
            raise ValueError("Transformer numerical candidate is unfinished")
        # Validate RNG encodings without changing the caller's random stream.
        for key in ("torch_rng_state", "data_loader_generator_state"):
            torch.Generator(device="cpu").set_state(payload[key])
        model.load_state_dict(payload["model_state_dict"])
        model.eval()
        scores = []
        with torch.no_grad():
            for start in range(0, len(data.validation_windows) if completed else 0, resolved["batch_size"]):
                check()
                batch = torch.from_numpy(np.array(data.validation_windows[start:start + resolved["batch_size"]], copy=True))
                normalized = (batch - mean) / scale
                if not torch.isfinite(normalized).all():
                    raise ValueError("Transformer numerical normalization is nonfinite")
                scores.append(model.anomaly_score(normalized).numpy())
        values = np.concatenate(scores) if completed else None
        loss = float(np.mean(values, dtype=np.float64)) if completed else None
        if completed and not np.isfinite(values).all():
            raise ValueError("Transformer numerical validation is nonfinite")
        if record is not None and (len(values) != record["validation_samples"]
                or not math.isclose(loss, record["validation_standardized_mse"], rel_tol=1e-7, abs_tol=1e-9)):
            raise ValueError("Transformer numerical validation evidence differs")
        recovered_record = None
        if completed:
            recovered_record = {"trial": number, "parameters": parameters, "completed_epoch": epoch,
                "validation_standardized_mse": loss, "validation_samples": len(values),
                "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "checkpoint": snapshot}
            validate_trial_record(recovered_record, number, parameters)
    trial_checkpoint(root, number, context, parameters, expected=snapshot, require_completed=record is not None)
    if _dataset_digest(data_path, check) != dataset_sha256:
        raise ValueError("Transformer numerical dataset changed during inspection")
    check()
    return {"trial": number, "completed_epoch": epoch, "validation_standardized_mse": loss,
            "action": "verify_completed" if record is not None else "adopt_completed" if completed else "resume",
            "completed_batches": payload.get("completed_batches", 0), "checkpoint": snapshot,
            "recovered_record": recovered_record,
            "numerical_status": "verified", "recovery_authorized": False}
