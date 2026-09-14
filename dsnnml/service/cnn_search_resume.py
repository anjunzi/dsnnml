"""Direct-lineage CNN search recovery with fail-closed cumulative budgets."""

import hashlib
import json
import math
import platform
import re
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path

from dsnnml.service.cnn_search_evidence import checkpoint_snapshot, validate_trial_record

MAX_STATE_BYTES = 2 * 1024 * 1024
MAX_RESERVED_EPOCHS = 256


def search_identity(context):
    import torch

    from dsnnml import __version__
    from dsnnml.service.cnn_execution import _sha256

    artifact = context.inputs["training_data"]
    path = artifact.local_path(verify_checksum=False)
    if path is None or not path.is_file():
        raise ValueError("HPO recovery requires a local training dataset")
    digest = _sha256(path, context)
    if artifact.checksum and artifact.checksum.split(":")[-1].lower() != digest:
        raise ValueError("CNN training_data checksum mismatch")
    device = torch.device(context.runtime.device)
    device_identity = {"type": device.type, "index": device.index}
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        device_identity.update(index=index, name=torch.cuda.get_device_name(index),
                               capability=list(torch.cuda.get_device_capability(index)))
    modules = [Path(__file__), Path(__file__).with_name("cnn_execution.py"),
               Path(__file__).with_name("cnn_search_execution.py"),
               Path(__file__).parents[1] / "models/cnn_field.py",
               Path(__file__).parents[1] / "domain/cnn_search.py"]
    return {"contract": "cnn-search-resume-v1", "service_version": __version__,
            "python": sys.version, "platform": platform.platform(),
            "dependencies": {name: version(name) for name in ("torch", "numpy", "onnx", "onnxruntime")},
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "device": device_identity, "component": context.component, "node_id": context.node_id,
            "execution_fingerprint": context.execution_fingerprint,
            "parameters": context.parameters, "dataset_sha256": digest,
            "input": artifact.fingerprint_dict(),
            "implementation": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in modules}}


def _source_state(context):
    source_id = context.runtime.metadata.get("resume_source_run_id") or ""
    if not source_id:
        return None, None
    source = context.runtime.sibling_workspace(source_id)
    if source == context.runtime.local_workspace():
        raise ValueError("HPO recovery source must be a different Run")
    root = source / "hpo"
    if not root.exists():
        # Absence cannot distinguish "never started" from deleted/lost evidence.
        raise ValueError("HPO recovery source has no budget journal; submit a new order to restart")
    if root.resolve() != root.absolute():
        raise ValueError("HPO recovery source is redirected")
    # Do not guess the latest attempt from mutable timestamps.
    attempts = []
    for path in root.iterdir():
        attempts.append(path)
        if len(attempts) > 1:
            raise ValueError("HPO recovery source has ambiguous attempts")
    if len(attempts) != 1 or not re.fullmatch(r"[0-9a-f]{32}", attempts[0].name):
        raise ValueError("HPO recovery source attempt is invalid")
    attempt = attempts[0]
    pointer = attempt / "search-state.json"
    if pointer.resolve(strict=True) != pointer.absolute() or not pointer.is_file():
        raise ValueError("HPO recovery journal is redirected or missing")
    with pointer.open("rb") as stream:
        raw = stream.read(MAX_STATE_BYTES + 1)
    if len(raw) > MAX_STATE_BYTES:
        raise ValueError("HPO recovery journal exceeds size limit")
    state = json.loads(raw)
    if not isinstance(state, dict) or state.get("run_id") != source_id:
        raise ValueError("HPO recovery journal source identity mismatch")
    return attempt, state


def prepare_recovery(context, journal, token):
    """Bind identity/budget before any candidate training or import begins."""
    identity = search_identity(context)
    attempt, source = _source_state(context)
    elapsed, reserved, records, partial = 0., 0, [], None
    source_id = ""
    if source is not None:
        if (source.get("schema_version") != "1.2" or source.get("kind") != "cnn_search_progress"
                or source.get("recovery_ready") is not True):
            raise ValueError("HPO recovery source has no trusted budget record; submit a new order to restart")
        if source.get("phase") not in {"failed", "canceled", "completed"}:
            raise ValueError("HPO recovery source stopped without a terminal budget record")
        if source.get("search_identity") != identity:
            raise ValueError("HPO recovery search/data/environment identity mismatch")
        if source.get("budget_scope") != "direct_retry_lineage":
            raise ValueError("HPO recovery budget scope mismatch")
        elapsed = source.get("elapsed_seconds_total")
        reserved = source.get("reserved_epochs")
        if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("HPO recovery elapsed budget is invalid")
        prior, observed = source.get("prior_elapsed_seconds"), source.get("elapsed_seconds_observed")
        if (any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in (prior, observed))
                or elapsed != prior + observed):
            raise ValueError("HPO recovery elapsed ledger is inconsistent")
        if type(reserved) is not int or not 0 <= reserved <= MAX_RESERVED_EPOCHS:
            raise ValueError("HPO recovery epoch budget is invalid")
        records = source.get("trials")
        if not isinstance(records, list) or len(records) > len(journal.candidates):
            raise ValueError("HPO recovery candidate count is invalid")
        if reserved < sum(p.get("epochs", 20) for p in journal.candidates[:len(records)]):
            raise ValueError("HPO recovery epoch budget undercounts completed candidates")
        for number, record in enumerate(records, 1):
            if not isinstance(record, dict) or not isinstance(record.get("checkpoint_pointer"), dict):
                raise ValueError("HPO recovery candidate record is invalid")
            validate_trial_record(record, number, journal.candidates[number - 1])
        if "active_checkpoint" not in source:
            raise ValueError("HPO recovery source has no active checkpoint declaration")
        partial = source["active_checkpoint"]
        if partial is not None:
            number = len(records) + 1
            if (not isinstance(partial, dict) or type(partial.get("trial")) is not int
                    or partial["trial"] != number or number > len(journal.candidates)
                    or partial.get("parameters") != journal.candidates[number - 1]
                    or not isinstance(partial.get("checkpoint_pointer"), dict)
                    or source.get("active_trial") != number or source["phase"] == "completed"):
                raise ValueError("HPO partial candidate record does not match plan")
            if reserved < sum(p.get("epochs", 20) for p in journal.candidates[:number]):
                raise ValueError("HPO recovery budget undercounts the active candidate")
        elif len(records) < len(journal.candidates):
            root = attempt / f"trial-{len(records) + 1:03d}/checkpoints/in_progress"
            if next(root.glob("*-resume.json"), None) is not None:
                raise ValueError("HPO source checkpoint is not linked to the search journal")
        source_id = source["run_id"]
    journal.transition("recovery_prepared", search_identity=identity, recovery_ready=True,
                       prior_elapsed_seconds=elapsed, reserved_epochs=reserved,
                       resume_source_job_id=source_id, resumed_trials=0)
    token.deadline -= elapsed
    if source is not None and (source.get("error") or {}).get("type") == "TimeoutError":
        raise TimeoutError("CNN HPO search budget already exhausted in source Run")
    token.raise_if_requested("hpo_recovery_prepared")
    return attempt, records, partial


def import_candidate(source_attempt, record, trial, token, *, require_completed=True):
    """Copy pinned bytes into the new candidate; the CNN executor validates payload."""
    pointer = record["checkpoint_pointer"]
    number = record["trial"]
    checkpoint_snapshot(source_attempt, number, trial.component, trial.node_id,
                        record["parameters"].get("epochs", 20), expected=pointer, cancellation_token=token,
                        require_completed=require_completed)
    if pointer["manifest"].get("execution_fingerprint") != trial.execution_fingerprint:
        raise ValueError("HPO recovery candidate execution fingerprint mismatch")
    relative = Path(pointer["path"])
    source_pointer = source_attempt / relative
    source_checkpoint = source_pointer.parent / pointer["manifest"]["checkpoint_file"]
    target = trial.runtime.local_workspace() / "checkpoints/in_progress"
    target.mkdir(parents=True, exist_ok=False)
    for source in (source_pointer, source_checkpoint):
        with source.open("rb") as src, (target / source.name).open("xb") as dst:
            limit = pointer["size_bytes"] if source == source_pointer else pointer["manifest"]["size_bytes"]
            copied = 0
            while True:
                token.raise_if_requested("hpo_checkpoint_import")
                chunk = src.read(min(1024 * 1024, limit - copied + 1))
                if not chunk:
                    break
                copied += len(chunk)
                if copied > limit:
                    raise ValueError("HPO recovery checkpoint changed during copy")
                dst.write(chunk)
    checkpoint_snapshot(trial.runtime.local_workspace().parent, number, trial.component, trial.node_id,
                        record["parameters"].get("epochs", 20), expected=pointer, cancellation_token=token,
                        require_completed=require_completed)
    # Bound expanded storage before weights_only loading in the CNN executor.
    with zipfile.ZipFile(target / source_checkpoint.name) as archive:
        entries = archive.infolist()
        if len(entries) > 4096 or sum(entry.file_size for entry in entries) > 1024 * 1024 * 1024:
            raise ValueError("HPO recovery checkpoint archive exceeds expanded bounds")
