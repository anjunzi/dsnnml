"""Bounded isolated numerical observation of a failed controlled CNN root.

No optimizer steps, checkpoint writes, new Run, reservation or recovery permit.
Only service-owned configuration and authoritative source IDs enter this seam.
"""

import hashlib
import io
import json
import os
import sys
import tempfile
import zipfile
from dataclasses import asdict
from pathlib import Path

from dsnnml.service.cnn_control_recovery import inspect_failed_control_source
from dsnnml.service.cnn_search_exit_evidence import _object, _read

MAX_CHECKPOINT_BYTES = 512 * 1024 * 1024


def inspect_numerical(repository, run_id, config, expected, scratch):
    """Worker-only entry; source observations are rechecked before returning."""
    import torch

    from dsnnml.domain.cnn_sample_provenance import validate_dataset_rows
    from dsnnml.models.cnn_designed import build_cnn_model
    from dsnnml.service.checkpoint_integrity import checkpoint_identity, inspect_checkpoint
    from dsnnml.service.cnn_control_authority import reconstruct_failed_control_attempt
    from dsnnml.service.cnn_control_order import plan_order_control
    from dsnnml.service.cnn_control_plan import read_control_plan
    from dsnnml.service.cnn_execution import (
        _controlled_training_fingerprint,
        _parameters,
        _sha256,
        _training_fingerprint,
        _validate_epoch_state,
    )
    from dsnnml.service.node_worker import NodeProcessExecutor
    from dsnnml.training.cnn_control_history import validate_control_history
    from dsnnml.training.cnn_data import open_cnn_dataset
    from dsnnml.training.parameter_control import LearningRateControl

    observed = inspect_failed_control_source(repository, run_id, config)
    if observed["evidence"] != expected:
        raise ValueError("control numerical source changed")
    record = repository.get_run_with_order(run_id)
    plan = plan_order_control(record["order"], device="cpu").plan
    request = reconstruct_failed_control_attempt(repository, repository.db_path.parent, run_id, plan)["request"]
    context = NodeProcessExecutor._context(request, None)
    parameters = _parameters(context)
    values = read_control_plan(plan)
    initial = LearningRateControl(**values["initial"])
    reference = values["policy_reference"]
    origin = expected["root_run_id"]
    identity = {"run_id": origin, "candidate_id": origin, "node_id": context.node_id,
        **{key: reference[key] for key in ("policy_id", "policy_version", "policy_sha256")}}
    fingerprint = {"initial": asdict(initial), "identity": identity, "contract": "cnn-controlled-epoch-v1"}
    root = context.runtime.local_workspace() / "checkpoints/in_progress"
    stem, _ = checkpoint_identity(context.component, context.node_id, context.execution_fingerprint)
    pointer = root / (stem + "-resume.json")
    pointer_raw = _read(pointer, 65536)
    manifest = json.loads(pointer_raw, object_pairs_hook=_object)
    size = manifest.get("size_bytes")
    if type(size) is not int or not 0 < size <= MAX_CHECKPOINT_BYTES:
        raise ValueError("control checkpoint size exceeds bounds")
    count = 0
    def consume(amount):
        nonlocal count
        count += amount
        if count > MAX_CHECKPOINT_BYTES + 1024 * 1024:
            raise ValueError("control checkpoint read limit")
    path, checked, status = inspect_checkpoint(root, context.component, context.node_id,
        context.execution_fingerprint, consume=consume)
    if status != "files_verified" or checked != manifest:
        raise ValueError("control checkpoint files rejected: " + status)
    raw = _read(path, size)
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != manifest["sha256"]:
        raise ValueError("control checkpoint changed")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = archive.infolist()
        if len(entries) > 4096 or sum(entry.file_size for entry in entries) > 1024 * 1024 * 1024:
            raise ValueError("control checkpoint expanded bounds exceeded")
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    artifact = context.inputs["training_data"]
    data_path = artifact.local_path(verify_checksum=False)
    if data_path is None:
        raise ValueError("control numerical dataset must be local")
    digest = _sha256(data_path, context)
    if artifact.checksum.split(":")[-1].lower() != digest:
        raise ValueError("control numerical dataset changed")
    if (type(payload) is not dict or any(payload.get(key) != manifest.get(key) for key in
            ("schema_version", "kind", "component", "node_id", "execution_fingerprint", "completed_epoch"))
            or payload.get("dataset_sha256") != digest or payload.get("training_device_type") != "cpu"
            or payload.get("training_device_index") is not None
            or payload.get("training_fingerprint") != _controlled_training_fingerprint(
                _training_fingerprint(context, parameters, digest), fingerprint)):
        raise ValueError("control numerical checkpoint identity differs")
    with torch.random.fork_rng(devices=[]), open_cnn_dataset(data_path, parameters, workspace=Path(scratch)) as data:
        validate_dataset_rows(artifact, data)
        normalization = {key: torch.from_numpy(value) for key, value in zip(
            ("input_mean", "input_scale", "output_mean", "output_scale"), data.training_statistics())}
        model = build_cnn_model(parameters).to("cpu")
        optimizer = torch.optim.Adam(model.parameters(), lr=parameters["lr"])
        epoch, _, _, _ = _validate_epoch_state(payload, model, optimizer, normalization, parameters,
            len(data.train_grids), torch.device("cpu"), control_initial=initial, control_identity=identity)
    control = validate_control_history(payload, initial, identity)
    observed["recheck"]()
    if (_read(pointer, 65536) != pointer_raw or _sha256(path, context) != manifest["sha256"]
            or _sha256(data_path, context) != digest):
        raise ValueError("control numerical files changed during inspection")
    return {"source_run_id": run_id, "source_record_sha256": expected["source_record_sha256"],
        "checkpoint_sha256": manifest["sha256"], "manifest_sha256": hashlib.sha256(pointer_raw).hexdigest(),
        "completed_epoch": epoch, "total_epochs": initial.epochs, "control_stopped": control.stopped,
        "numerical_status": "verified", "training_ready": False}


def preview_control_numerical(repository, run_id, config, *, cancellation_token=None):
    """45-second owned Windows preview; persists supervision, not source changes."""
    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.cnn_control_preview_owner import run_persistent_control_preview

    if os.name != "nt":
        raise ValueError("control numerical preview requires Windows ownership")
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("control_numerical_before_read")
    source = inspect_failed_control_source(repository, run_id, config)
    request = json.dumps({"jobs_root": str(repository.db_path.parent), "run_id": run_id,
        "registry_root": config.registry_root, "qualifications_path": config.qualifications_path,
        "expected": source["evidence"]}, allow_nan=False).encode("utf-8")
    with tempfile.TemporaryDirectory(prefix="dsnnml-control-numerical-") as directory:
        output = Path(directory) / "report.json"
        stopped = run_persistent_control_preview(Path(config.registry_root) / ".numerical-owner",
            [sys.executable, "-B", "-m", "dsnnml.service.cnn_control_numerical", str(output)],
            request=request, timeout=45, cancellation_token=cancellation_token)
        if cancellation_token is not None and (stopped.get("canceled") or cancellation_token.is_requested):
            raise CancellationRequested(cancellation_token.reason, "control_numerical_stopped")
        if stopped["timed_out"] or stopped["tree"]["exitcode"] != 0:
            raise ValueError("control numerical source invalid or preview timed out")
        result = json.loads(_read(output, 8192), object_pairs_hook=_object)
    source["recheck"]()
    if (result.get("source_run_id") != run_id or result.get("source_record_sha256") != source["evidence"]["source_record_sha256"]
            or result.get("numerical_status") != "verified" or result.get("training_ready") is not False):
        raise ValueError("control numerical report differs")
    return result


def main():
    import onnx  # noqa: F401 -- Windows DLL ordering before Torch

    from dsnnml.service.cnn_control_config import CNNControlServiceConfig
    from dsnnml.service.order_repository import ReadOnlyRunRepository

    raw = sys.stdin.buffer.read(2 * 1024 * 1024 + 1)
    if len(raw) > 2 * 1024 * 1024:
        raise ValueError("control numerical request exceeds bounds")
    request = json.loads(raw, object_pairs_hook=_object)
    output = Path(sys.argv[1])
    config = CNNControlServiceConfig(request["registry_root"], request["qualifications_path"])
    repository = ReadOnlyRunRepository(Path(request["jobs_root"]) / "control_plane.sqlite3")
    result = inspect_numerical(repository, request["run_id"], config, request["expected"], output.parent)
    output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
