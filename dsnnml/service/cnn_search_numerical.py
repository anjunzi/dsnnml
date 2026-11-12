"""Internal HPO numerical observation. No training, publication or source writes."""

import hashlib
import io
import json
import zipfile
from dataclasses import replace
from pathlib import Path

from dsnnml.service.cnn_search_exit_authority import inspect_hpo_recovery_files
from dsnnml.service.cnn_search_exit_evidence import _object, _read


def parallel_observation(repository, jobs_root, job_id):
    from dsnnml.service.cnn_parallel_recovery import prepare_parallel_retry_admission

    record = repository.get_run_with_order(job_id)
    if not isinstance(record, dict):
        raise ValueError("parallel numerical source missing")
    authority = prepare_parallel_retry_admission(repository, jobs_root, job_id, record["order"])
    return authority, {"sources": authority["sources"], "plan": authority["plan"]}


def inspect_numerical(repository, jobs_root, job_id, expected, scratch, *, parallel=False):
    """Called in an isolated timed process; observations are not permits."""
    import torch

    from dsnnml.models.cnn_designed import build_cnn_model
    from dsnnml.service.cnn_execution import (
        _parameters,
        _training_fingerprint,
        _validate_epoch_state,
    )
    from dsnnml.service.cnn_search_resume import search_identity
    from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionRequest
    from dsnnml.training.cnn_data import open_cnn_dataset

    if parallel:
        from dsnnml.service.cnn_parallel_execution import (
            parallel_search_identity as search_identity,
        )

        authority, observed = parallel_observation(repository, jobs_root, job_id)
        if observed != expected:
            raise ValueError("parallel numerical source observation changed")
        context = authority["contexts"][job_id]
        request = NodeExecutionRequest(request_id=context.request_id, envelope=context.envelope, runtime=context.runtime)
        attempt = Path(expected["plan"]["source_attempt"])
        journal_sha256 = expected["plan"]["source_journal_sha256"]
    else:
        if inspect_hpo_recovery_files(repository, jobs_root, job_id) != expected:
            raise ValueError("HPO numerical source observation changed")
        attempt = Path(jobs_root).absolute() / job_id / "hpo" / expected["attempt"]
        request = NodeExecutionRequest.from_dict(json.loads(
            _read(attempt / "supervised-request.json", 8 * 1024 * 1024), object_pairs_hook=_object))
        journal_sha256 = expected["journal_sha256"]
    state_bytes = _read(attempt / ("parallel-search-state.json" if parallel else "search-state.json"), 2 * 1024 * 1024)
    if hashlib.sha256(state_bytes).hexdigest() != journal_sha256:
        raise ValueError("HPO numerical source journal changed")
    state = json.loads(state_bytes, object_pairs_hook=_object)
    envelope = request.envelope
    context = NodeExecutionContext(component=envelope.component, node_id=envelope.node_id,
        stage_id=envelope.stage_id, inputs=envelope.inputs, execution_fingerprint=envelope.execution_fingerprint,
        envelope=envelope, runtime=request.runtime, request_id=request.request_id)
    identity = search_identity(context)
    if identity != state["search_identity"] or context.runtime.device != "cpu":
        raise ValueError("HPO search implementation/data/runtime identity differs")
    if parallel:
        records, completed = [], set()
        for candidate in expected["plan"]["source_candidates"]:
            if candidate["status"] == "pending":
                continue
            record = {**(candidate["record"] or {}), "trial": candidate["trial"],
                "parameters": candidate["parameters"], "checkpoint_pointer": candidate["checkpoint_pointer"]}
            records.append(record)
            if candidate["status"] == "completed":
                completed.add(candidate["trial"])
    else:
        records = list(state["trials"])
        completed = {record["trial"] for record in records}
        if state["active_checkpoint"] is not None:
            records.append(state["active_checkpoint"])
    checked = []
    with torch.random.fork_rng(devices=[]):
        for record in records:
            pointer = record["checkpoint_pointer"]
            manifest = pointer["manifest"]
            trial = replace(context, execution_fingerprint=manifest["execution_fingerprint"],
                envelope=replace(envelope, parameters=record["parameters"],
                                 execution_fingerprint=manifest["execution_fingerprint"]))
            parameters = _parameters(trial)
            # Scope is ordinary HPO, not candidate weight inheritance.
            if "incremental" in parameters:
                raise ValueError("incremental HPO numerical inspection is not supported")
            checkpoint = attempt / pointer["path"]
            raw = _read(checkpoint.parent / manifest["checkpoint_file"], manifest["size_bytes"])
            if len(raw) != manifest["size_bytes"] or hashlib.sha256(raw).hexdigest() != manifest["sha256"]:
                raise ValueError("HPO numerical checkpoint changed")
            with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                entries = archive.infolist()
                if len(entries) > 4096 or sum(e.file_size for e in entries) > 1024 * 1024 * 1024:
                    raise ValueError("HPO numerical archive exceeds expanded bounds")
            payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            if (not isinstance(payload, dict) or any(payload.get(k) != manifest.get(k) for k in (
                    "schema_version", "kind", "component", "node_id", "execution_fingerprint",
                    "completed_epoch", "completed_batches"))
                    or payload.get("training_fingerprint") != _training_fingerprint(
                        trial, parameters, identity["dataset_sha256"])
                    or payload.get("dataset_sha256") != identity["dataset_sha256"]
                    or payload.get("training_device_type") != "cpu"
                    or payload.get("training_device_index") is not None):
                raise ValueError("HPO numerical payload identity differs")
            path = trial.inputs["training_data"].local_path(verify_checksum=False)
            with open_cnn_dataset(path, parameters, workspace=Path(scratch)) as data:
                normalization = {key: torch.from_numpy(value) for key, value in zip(
                    ("input_mean", "input_scale", "output_mean", "output_scale"), data.training_statistics())}
                model = build_cnn_model(parameters).to("cpu")
                optimizer = torch.optim.Adam(model.parameters(), lr=parameters["lr"])
                epoch, _, best_epoch, best_loss = _validate_epoch_state(
                    payload, model, optimizer, normalization, parameters, len(data.train_grids), torch.device("cpu"))
            if record["trial"] in completed and (
                    record["best_epoch"] != best_epoch or record["best_val_loss"] != best_loss):
                raise ValueError("HPO selected metrics differ from numerical state")
            checked.append({"trial": record["trial"], "completed_epoch": epoch,
                            "completed_batches": payload.get("completed_batches", 0)})
            del payload, raw, model, optimizer
    observed = (parallel_observation(repository, jobs_root, job_id)[1] if parallel
                else inspect_hpo_recovery_files(repository, jobs_root, job_id))
    if search_identity(context) != identity or observed != expected:
        raise ValueError("HPO source changed during numerical observation")
    return {"source_job_id": job_id, "numerical_status": "verified", "search_identity_status": "verified",
            "journal_sha256": journal_sha256, "checked_trials": checked,
            "recovery_authorized": False}


def main():
    import sys

    import onnx  # noqa: F401 -- import before Torch for Windows native DLL ordering

    from dsnnml.service.order_repository import ReadOnlyRunRepository

    raw = sys.stdin.buffer.read(8 * 1024 * 1024 + 1)
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError("oversized HPO numerical request")
    request = json.loads(raw, object_pairs_hook=_object)
    output = Path(sys.argv[1])
    repository = ReadOnlyRunRepository(Path(request["jobs_root"]) / "control_plane.sqlite3")
    parallel = request.get("parallel", False)
    if type(parallel) is not bool:
        raise ValueError("invalid HPO preview mode")
    result = inspect_numerical(repository, request["jobs_root"], request["job_id"], request["expected"], output.parent,
        parallel=parallel)
    output.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
