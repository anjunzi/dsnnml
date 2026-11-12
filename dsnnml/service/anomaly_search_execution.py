"""Internal serial Transformer search; public recovery admission is not wired.

An existing attempt is never restarted implicitly. Candidate checkpoints and
progress remain available for the subsequent explicit recovery implementation.
"""

import hashlib
import json
import math
import shutil
import time
from dataclasses import replace
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.anomaly_execution import _write_json, execute_transformer_anomaly
from dsnnml.service.anomaly_search_evidence import (
    search_identity,
    trial_checkpoint,
    trial_fingerprint,
    validate_trial_record,
)
from dsnnml.service.anomaly_search_plan import _context, plan_anomaly_search
from dsnnml.service.cnn_execution import _publish, _staging_directory
from dsnnml.service.node_runner import NodeExecutionResult, NodeRuntimeResources
from dsnnml.training.hpo import _budget_check


class _Deadline:
    def __init__(self, token, seconds):
        self.token, self.check = token, _budget_check(seconds, None)

    def raise_if_requested(self, point=""):
        if self.token is not None:
            self.token.raise_if_requested(point)
        self.check()


def _hash(path, token):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            token.raise_if_requested("anomaly_search_hash")
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def execute_anomaly_search(context, *, _recovery=None, _authority_check=None):
    candidates = plan_anomaly_search(context)
    runtime = context.runtime
    declared_source = runtime.metadata.get("resume_source_run_id") if runtime else None
    if (runtime is None or runtime.device != "cpu"
            or (declared_source and (not isinstance(_recovery, dict) or _authority_check is None
                                     or _recovery.get("source_run_id") != declared_source))
            or "overrides" in runtime.metadata or set(context.inputs) != {"training_data"}):
        raise ValueError("Transformer search requires a fresh independent CPU Run")
    spec = context.parameters["hpo"]
    token = _Deadline(context.cancellation_token, spec["timeout_seconds"])
    token.raise_if_requested("anomaly_search_start")
    artifact = context.inputs["training_data"]
    if artifact.metadata.get("contract_id", "window-anomaly-v1") not in {"window-anomaly-v1", "window-anomaly-search-v1"}:
        raise ValueError("Transformer search requires a window anomaly dataset contract")
    if _authority_check is not None:
        _authority_check()
    workspace = runtime.local_workspace()
    root = workspace / "anomaly-search"
    recovery = None
    inherited_elapsed = 0.0
    if _recovery is not None:
        from dsnnml.service.anomaly_search_import import import_recovery

        if not isinstance(_recovery, dict) or set(_recovery) != {
                "source_root", "dataset_sha256", "source_run_id", "source_status", "charged_elapsed_seconds"}:
            raise ValueError("Transformer internal recovery requires explicit source evidence")
        import_started = time.monotonic()
        recovery = import_recovery(context, target_root=root, cancellation_token=context.cancellation_token, **_recovery)
        inherited_elapsed = _recovery["charged_elapsed_seconds"] + time.monotonic() - import_started
        remaining = spec["timeout_seconds"] - inherited_elapsed
        if remaining <= 0:
            raise TimeoutError("Transformer recovery budget exhausted after import")
        token = _Deadline(context.cancellation_token, remaining)
    else:
        try:
            root.mkdir()
        except FileExistsError as error:
            raise ValueError("Transformer search attempt already exists; implicit restart is forbidden") from error
    started = time.monotonic()
    state = {"schema_version": "1.1", "run_id": runtime.run_id, "node_id": context.node_id,
             "phase": "preparing", "trials": [], "reserved_epochs": 0, "selected_trial": None,
             "resume_supported": False, "timeout_seconds": spec["timeout_seconds"], "active_trial": 0}
    if recovery is not None:
        state["trials"] = [item["recovered_record"] for item in recovery["observations"]
                           if item["action"] in {"verify_completed", "adopt_completed"}]
        state["reserved_epochs"] = recovery["prior_reserved_epochs"]
        state["active_trial"] = sum(item["action"] != "start" for item in recovery["observations"])
        state["dataset_sha256"] = recovery["search_identity"]["value"]["dataset_sha256"]
        state["search_identity"] = recovery["search_identity"]
        state["phase"] = ("training_candidate" if state["active_trial"] > len(state["trials"])
                          else "candidate_completed" if state["trials"] else "preparing")
    def progress(phase):
        state.update(phase=phase, elapsed_seconds=inherited_elapsed + time.monotonic() - started)
        _write_json(root / "progress.json", state)
    try:
        progress(state["phase"])
        artifact = context.inputs["training_data"]
        artifact.validate()
        pinned_path = root / "dataset.npz"
        if recovery is None:
            source = artifact.local_path()
            if source is None or not source.is_file() or source.suffix.lower() != ".npz":
                raise ValueError("Transformer search requires local NPZ data")
            with source.open("rb") as incoming, pinned_path.open("xb") as outgoing:
                while True:
                    token.raise_if_requested("anomaly_search_pin_data")
                    chunk = incoming.read(1024 * 1024)
                    if not chunk:
                        break
                    outgoing.write(chunk)
        dataset_sha = _hash(pinned_path, token)
        if recovery is not None and dataset_sha != state["dataset_sha256"]:
            raise ValueError("Transformer imported dataset changed before execution")
        if artifact.checksum and artifact.checksum.split(":")[-1].lower() != dataset_sha:
            raise ValueError("Transformer search source checksum mismatch")
        pinned = replace(artifact, uri=pinned_path.as_uri(), checksum="sha256:" + dataset_sha)
        state["dataset_sha256"] = dataset_sha
        state["search_identity"] = search_identity(context, dataset_sha, candidates)
        contexts = []
        for number, parameters in enumerate(candidates, 1):
            if _authority_check is not None:
                _authority_check()
            token.raise_if_requested("anomaly_search_before_candidate")
            if _hash(pinned_path, token) != dataset_sha:
                raise ValueError("Transformer search pinned data changed")
            trial_dir = root / f"trial-{number:03d}"
            action = recovery["observations"][number - 1]["action"] if recovery else "start"
            if action == "start":
                trial_dir.mkdir()
            fingerprint = trial_fingerprint(context.execution_fingerprint, dataset_sha, number, parameters)
            trial = replace(_context(context, parameters), execution_fingerprint=fingerprint,
                inputs={"training_data": pinned}, cancellation_token=token,
                runtime=NodeRuntimeResources.from_local_workspace(runtime.run_id, trial_dir, device="cpu"))
            if trial.envelope is not None:
                trial = replace(trial, envelope=replace(trial.envelope, execution_fingerprint=fingerprint,
                                                       inputs={"training_data": pinned}))
            contexts.append(trial)
            if action in {"verify_completed", "adopt_completed"}:
                trial_checkpoint(root, number, trial, parameters, expected=state["trials"][number - 1]["checkpoint"], token=token)
                continue
            if action == "start":
                state["reserved_epochs"] += parameters["epochs"]
            state["active_trial"] = number
            progress("training_candidate")
            result = execute_transformer_anomaly(trial, _selection_only=True)
            value = result.metrics.get("validation_standardized_mse")
            if (type(value) not in (int, float) or not math.isfinite(value) or value < 0
                    or result.outputs.get("completed_epoch") != parameters["epochs"]
                    or result.artifacts or result.output_artifacts):
                raise ValueError("Transformer candidate returned invalid selection evidence")
            record = {"trial": number, "parameters": parameters,
                "validation_standardized_mse": float(value), "completed_epoch": parameters["epochs"],
                "validation_samples": result.outputs["validation_samples"],
                "trainable_parameter_count": result.outputs["trainable_parameter_count"],
                "checkpoint": trial_checkpoint(root, number, trial, parameters, token=token)}
            validate_trial_record(record, number, parameters)
            state["trials"].append(record)
            progress("candidate_completed")
        for number, (trial, record) in enumerate(zip(contexts, state["trials"]), 1):
            trial_checkpoint(root, number, trial, candidates[number - 1], expected=record["checkpoint"], token=token)
        selected = min(range(len(candidates)), key=lambda index: state["trials"][index]["validation_standardized_mse"])
        state["selected_trial"] = selected + 1
        progress("delivering")
        if _authority_check is not None:
            _authority_check()
        if _hash(pinned_path, token) != dataset_sha:
            raise ValueError("Transformer search pinned data changed before delivery")
        result = execute_transformer_anomaly(contexts[selected], _require_completed=True)
        trial_checkpoint(root, selected + 1, contexts[selected], candidates[selected],
                         expected=state["trials"][selected]["checkpoint"], token=token)
        if result.outputs["summary"]["resumed_from_epoch"] != candidates[selected]["epochs"]:
            raise ValueError("selected Transformer was not restored from its final checkpoint")
        report = {"schema_version": "1.1", "strategy": "serial_finite_candidates",
                  "objective": "final_epoch_validation_standardized_mse", "direction": "minimize",
                  "tie_break": "candidate_order", "trials": state["trials"], "selected_trial": selected + 1,
                  "dataset_sha256": dataset_sha, "reserved_epochs": state["reserved_epochs"],
                  "search_identity_sha256": state["search_identity"]["sha256"],
                  "delivery_policy": "selected_final_checkpoint_without_retraining", "resume_supported": False}
        if recovery is not None:
            report["recovery"] = {"source_run_id": recovery["source_run_id"],
                "source_progress_sha256": recovery["progress_sha256"], "inherited_elapsed_seconds": inherited_elapsed,
                "actions": [{"trial": item["trial"], "action": item["action"]} for item in recovery["observations"]]}
        targets = {"model": workspace / "onnx/blackbox_step.onnx",
                   "checkpoint": workspace / "anomaly/transformer_anomaly.pt",
                   "report": workspace / "anomaly/report.json", "base_card": workspace / "anomaly/card.json"}
        card = json.loads(Path(result.artifacts["base_card"]).read_text(encoding="utf-8"))
        card["training"].update(hpo=report, resume_supported=False)
        card["artifacts"] = {"onnx_step_model": str(targets["model"]), "checkpoint": str(targets["checkpoint"]),
                             "report": str(targets["report"])}
        detail = json.loads(Path(result.artifacts["report"]).read_text(encoding="utf-8"))
        detail["hpo"] = report
        with _staging_directory(workspace) as staging:
            shutil.copyfile(result.artifacts["model"], staging / "model.onnx")
            shutil.copyfile(result.artifacts["checkpoint"], staging / "checkpoint.pt")
            for name, value in (("report.json", detail), ("base-card.json", card), ("card.json", card)):
                _write_json(staging / name, value)
            progress("publishing")
            if _authority_check is not None:
                _authority_check()
            _publish([(staging / "model.onnx", targets["model"]), (staging / "checkpoint.pt", targets["checkpoint"]),
                      (staging / "report.json", targets["report"]), (staging / "base-card.json", targets["base_card"]),
                      (staging / "card.json", workspace / "card.json")], replace(context, cancellation_token=token))
        progress("completed")
        summary = {**result.outputs["summary"], "hpo": report, "resume_supported": False,
                   "onnx_step_model": str(targets["model"])}
        output = ArtifactRef.from_local_file(f"{runtime.run_id}:{context.node_id}:anomaly_scores", targets["model"],
            kind="model", format="onnx", metadata=dict(result.output_artifacts["anomaly_scores"].metadata))
        return NodeExecutionResult(metrics=result.metrics, outputs={"summary": summary},
            artifacts={key: str(value) for key, value in targets.items()}, output_artifacts={"anomaly_scores": output})
    except Exception as error:
        state["interrupted_phase"] = state["phase"]
        state["error_type"] = type(error).__name__
        try:
            progress("canceled" if isinstance(error, CancellationRequested) else "failed")
        except OSError:
            pass  # Preserve the original failure; no implicit training retry.
        raise
