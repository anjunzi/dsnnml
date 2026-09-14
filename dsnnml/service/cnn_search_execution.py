"""One bounded CNN search inside the existing isolated production node."""

from __future__ import annotations

import hashlib
import json
import shutil
import time
import uuid
from dataclasses import replace
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cnn_search import plan_cnn_search
from dsnnml.service.node_runner import NodeExecutionResult, NodeRuntimeResources


class _SearchDeadline:
    def __init__(self, token, seconds):
        self.token = token
        self.deadline = time.monotonic() + seconds

    def raise_if_requested(self, safe_point=""):
        if self.token is not None:
            self.token.raise_if_requested(safe_point)
        if time.monotonic() >= self.deadline:
            raise TimeoutError("CNN HPO cooperative time budget exceeded at " + safe_point)


def execute_cnn_search(context):
    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.cnn_search_journal import SearchJournal

    plan_cnn_search(context.parameters)  # Reject bad plans before creating progress files.
    attempt = context.runtime.local_workspace() / "hpo" / uuid.uuid4().hex
    journal = SearchJournal(attempt, context)
    try:
        result = _execute_cnn_search(context, journal)
        journal.transition("completed")
        return result
    except Exception as error:
        phase = "canceled" if isinstance(error, CancellationRequested) else "failed"
        try:
            journal.transition(phase, error={"type": type(error).__name__, "message": str(error)[:2000]})
        except OSError as journal_error:
            # Preserve the original training/cancellation error if disk is unavailable.
            error.search_journal_error = str(journal_error)
        raise


def _execute_cnn_search(context, journal):
    from dsnnml.service.cnn_execution import (
        _parameters,
        _publish,
        _staging_directory,
        execute_cnn_field,
    )
    from dsnnml.training.logger import TrainingLogger

    candidates = plan_cnn_search(context.parameters)
    spec = context.parameters["hpo"]
    runtime = context.runtime
    workspace = runtime.local_workspace()
    # A retry gets a fresh search attempt. Do not imply cross-Run search resume
    # from an individual candidate's final-epoch recovery point.
    attempt = journal.attempt
    token = _SearchDeadline(context.cancellation_token, spec["timeout_seconds"])
    contexts = []
    for index, parameters in enumerate(candidates):
        trial_root = attempt / f"trial-{index + 1:03d}"
        trial_root.mkdir(parents=True)
        fingerprint = hashlib.sha256(json.dumps({"contract": "cnn-search-v1", "parent": context.execution_fingerprint,
            "parameters": parameters, "trial": index}, sort_keys=True).encode()).hexdigest()
        trial = replace(context, execution_fingerprint=fingerprint, cancellation_token=token,
            envelope=replace(context.envelope, parameters=parameters, execution_fingerprint=fingerprint) if context.envelope else None,
            payload={"parameters": parameters}, runtime=NodeRuntimeResources.from_local_workspace(
                runtime.run_id, trial_root, device=runtime.device, metadata={"defer_cnn_checkpoint_cleanup": True}))
        _parameters(trial)
        contexts.append(trial)
    report = {"schema_version": "1.0", "strategy": "seeded_finite_candidates", "objective": "minimum_validation_standardized_mse",
              "search_spec": spec, "trials": [], "search_resume_supported": False,
              "timeout_policy": "cooperative_safe_points", "test_used_for_selection": False}
    with TrainingLogger(workspace / "events.jsonl", job_id=runtime.run_id, subject_id=runtime.run_id,
                        mode="a", context={"node_id": context.node_id, "component": context.component}) as log:
        log.search_progress("start", max_trials=len(contexts), timeout_seconds=spec["timeout_seconds"])
        for index, trial in enumerate(contexts):
            token.raise_if_requested("hpo_before_trial")
            journal.transition("trial_running", active_trial=index + 1)
            result = execute_cnn_field(trial, _selection_only=True)
            record = {"trial": index + 1, "parameters": candidates[index], **result.outputs}
            journal.record_trial(record, trial.runtime.local_workspace(), cancellation_token=token)
            token.raise_if_requested("hpo_after_trial")
            report["trials"].append(record)
            log.search_progress("trial_completed", **record)
        journal.verify_completed_trials(cancellation_token=token)
        selected = min(range(len(contexts)), key=lambda i: report["trials"][i]["best_val_loss"])
        report["selected_trial"] = selected + 1
        journal.transition("selected_delivery", selected_trial=selected + 1)
        token.raise_if_requested("hpo_before_selected_delivery")
        result = execute_cnn_field(contexts[selected], _require_completed=True)
        # The selected candidate's completed checkpoint must have prevented a
        # second fit; otherwise selection and delivery would refer to different runs.
        if result.outputs["summary"]["resumed_from_epoch"] != candidates[selected].get("epochs", 20):
            raise ValueError("HPO selected candidate checkpoint was not restored")
        card = json.loads(Path(result.artifacts["base_card"]).read_text(encoding="utf-8"))
        if card["training"]["best_val_loss"] != report["trials"][selected]["best_val_loss"]:
            raise ValueError("HPO selected validation metric changed before delivery")
        targets = {"model": workspace / "onnx/blackbox_step.onnx", "checkpoint": workspace / "cnn/cnn_field.pt",
                   "report": workspace / "cnn/report.json", "base_card": workspace / "cnn/card.json"}
        summary = {**result.outputs["summary"], "hpo": report, "onnx_step_model": str(targets["model"]),
                   "resume_supported": False, "resume_granularity": "none", "resumed_from_epoch": 0,
                   "resume_status": "search_restart", "resume_source_job_id": ""}
        summary.pop("resumed_from_batch", None)
        card["job_id"] = card["subject_id"] = runtime.run_id
        card["training"].update({key: summary[key] for key in (
            "hpo", "resume_supported", "resume_granularity", "resumed_from_epoch", "resume_status", "resume_source_job_id")})
        card["training"].pop("resumed_from_batch", None)
        card["artifacts"] = {"onnx_step_model": str(targets["model"]), "checkpoint": str(targets["checkpoint"]),
                             "report": str(targets["report"]), "event_log": str(workspace / "events.jsonl")}
        with _staging_directory(workspace) as staging:
            shutil.copyfile(result.artifacts["model"], staging / "model.onnx")
            shutil.copyfile(result.artifacts["checkpoint"], staging / "checkpoint.pt")
            for name, value in (("card.json", card), ("base-card.json", card),
                                ("report.json", {"hpo": report, "training": card["training"], "evaluation": card["evaluation"]})):
                (staging / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            token.raise_if_requested("hpo_before_publish")
            journal.transition("publishing")
            _publish([(staging / "model.onnx", targets["model"]), (staging / "checkpoint.pt", targets["checkpoint"]),
                      (staging / "report.json", targets["report"]), (staging / "base-card.json", targets["base_card"]),
                      (staging / "card.json", workspace / "card.json")], replace(context, cancellation_token=token))
        log.search_progress("completed", selected_trial=selected + 1)
    output = ArtifactRef.from_local_file(f"{runtime.run_id}:{context.node_id}:predictions", targets["model"],
        kind="model", format="onnx", metadata=dict(result.output_artifacts["predictions"].metadata))
    return NodeExecutionResult(metrics=result.metrics, artifacts={key: str(path) for key, path in targets.items()},
                               outputs={"summary": summary}, output_artifacts={"predictions": output})
