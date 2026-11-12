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
from dsnnml.service.cnn_search_selection import select_cnn_search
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
    search_root = context.runtime.local_workspace() / "hpo"
    try:
        # Atomically reserve this Run, including against concurrent invocations.
        search_root.mkdir()
    except FileExistsError as error:
        raise ValueError("HPO Run already has a search attempt; use retry with a new Run") from error
    attempt = search_root / uuid.uuid4().hex
    journal = SearchJournal(attempt, context)
    try:
        result = _execute_cnn_search(context, journal)
        journal.transition("completed")
        return result
    except Exception as error:
        phase = "canceled" if isinstance(error, CancellationRequested) else "failed"
        if journal.state["phase"] == "trial_importing":
            # A failed/partial import must not become a fresh search on retry.
            journal.state = {**journal.state, "recovery_ready": False}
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
    from dsnnml.service.cnn_search_resume import (
        MAX_RESERVED_EPOCHS,
        import_candidate,
        prepare_recovery,
        search_identity,
    )
    from dsnnml.training.logger import TrainingLogger

    candidates = plan_cnn_search(context.parameters)
    spec = context.parameters["hpo"]
    runtime = context.runtime
    workspace = runtime.local_workspace()
    # Own a new attempt; only explicit direct-lineage recovery may import state.
    attempt = journal.attempt
    token = _SearchDeadline(context.cancellation_token, spec["timeout_seconds"])
    source_attempt, recovered, partial = prepare_recovery(replace(context, cancellation_token=token), journal, token)
    resumed_candidate = None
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
              "search_spec": spec, "trials": [], "search_resume_supported": True,
              "timeout_policy": "cooperative_direct_retry_lineage", "test_used_for_selection": False}
    with TrainingLogger(workspace / "events.jsonl", job_id=runtime.run_id, subject_id=runtime.run_id,
                        mode="a", context={"node_id": context.node_id, "component": context.component}) as log:
        log.search_progress("start", max_trials=len(contexts), timeout_seconds=spec["timeout_seconds"])
        for index, trial in enumerate(contexts):
            token.raise_if_requested("hpo_before_trial")
            if hasattr(journal, "supervised_recheck"):
                journal.supervised_recheck()
            is_recovered = index < len(recovered)
            is_partial = partial is not None and partial["trial"] == index + 1
            required_progress = None
            if is_recovered:
                journal.transition("trial_importing", active_trial=index + 1)
                import_candidate(source_attempt, recovered[index], trial, token)
            elif is_partial:
                journal.transition("trial_importing", active_trial=index + 1)
                import_candidate(source_attempt, partial, trial, token, require_completed=False)
                manifest = partial["checkpoint_pointer"]["manifest"]
                required_progress = (manifest["completed_epoch"], manifest.get("completed_batches", 0))
                replay = int(required_progress[0] < candidates[index].get("epochs", 20))
                reserved = journal.state["reserved_epochs"] + replay
                if reserved > MAX_RESERVED_EPOCHS:
                    raise TimeoutError("CNN HPO cumulative replay epoch budget exhausted")
                journal.transition("trial_resuming", active_trial=index + 1, reserved_epochs=reserved)
            else:
                reserved = journal.state["reserved_epochs"] + candidates[index].get("epochs", 20)
                if reserved > MAX_RESERVED_EPOCHS:
                    raise TimeoutError("CNN HPO cumulative reserved epoch budget exhausted")
                journal.transition("trial_running", active_trial=index + 1, reserved_epochs=reserved)
            try:
                result = execute_cnn_field(trial, _selection_only=True, _require_completed=is_recovered,
                    _required_progress=required_progress, _checkpoint_observer=lambda: journal.record_progress(index + 1))
            except ValueError:
                if is_partial:
                    journal.state = {**journal.state, "recovery_ready": False}
                raise
            if is_partial:
                resumed_candidate = {"trial": index + 1, "resumed_from_epoch": required_progress[0],
                                     "resumed_from_batch": required_progress[1], "replay_reserved_epochs": replay}
                journal.transition("trial_resuming", resumed_candidate=resumed_candidate)
            record = {"trial": index + 1, "parameters": candidates[index], **result.outputs}
            if is_recovered and any(record[key] != recovered[index][key] for key in ("best_epoch", "best_val_loss")):
                raise ValueError("HPO recovered candidate metric disagrees with checkpoint")
            journal.record_trial(record, trial.runtime.local_workspace(), cancellation_token=token)
            if is_recovered:
                journal.transition("trial_completed", resumed_trials=index + 1)
            token.raise_if_requested("hpo_after_trial")
            report["trials"].append(record)
            log.search_progress("trial_reused" if is_recovered else "trial_completed", **record)
            if is_partial:
                log.search_progress("trial_resumed", **resumed_candidate)
        journal.verify_completed_trials(cancellation_token=token)
        if search_identity(replace(context, cancellation_token=token)) != journal.state["search_identity"]:
            raise ValueError("HPO search data or environment changed before selection")
        selected, selection_report = select_cnn_search(context.parameters, report["trials"])
        report.update(selection_report)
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
                   "resume_supported": True, "resume_granularity": (
                       "candidate_batch" if resumed_candidate["resumed_from_batch"] else "candidate_epoch"
                   ) if resumed_candidate else "completed_candidate", "resumed_from_epoch": 0,
                   "resume_status": "search_resumed" if recovered or resumed_candidate else "search_started",
                   "resume_source_job_id": journal.state["resume_source_job_id"],
                   "resumed_trials": len(recovered), "resumed_candidate": resumed_candidate, "search_budget": {
                       "scope": "direct_retry_lineage", "timeout_seconds": spec["timeout_seconds"],
                       "prior_elapsed_seconds": journal.state["prior_elapsed_seconds"],
                       "reserved_epochs": journal.state["reserved_epochs"], "max_reserved_epochs": MAX_RESERVED_EPOCHS}}
        summary.pop("resumed_from_batch", None)
        if journal.state.get("supervised_source_receipt_sha256"):
            summary["supervised_exit_recovery"] = {
                "source_job_id": journal.state["resume_source_job_id"],
                "receipt_sha256": journal.state["supervised_source_receipt_sha256"],
                "charged_prior_seconds": journal.state["prior_elapsed_seconds"],
                "description_zh": "已核对直接失败Run及监督退出证据，累计时间按监督上界扣除；不是重新开始搜索。",
            }
        card["job_id"] = card["subject_id"] = runtime.run_id
        card["training"].update({key: summary[key] for key in (
            "hpo", "resume_supported", "resume_granularity", "resumed_from_epoch", "resume_status", "resume_source_job_id",
            "resumed_trials", "resumed_candidate", "search_budget")})
        card["training"].pop("resumed_from_batch", None)
        if "supervised_exit_recovery" in summary:
            card["training"]["supervised_exit_recovery"] = summary["supervised_exit_recovery"]
        card["artifacts"] = {"onnx_step_model": str(targets["model"]), "checkpoint": str(targets["checkpoint"]),
                             "report": str(targets["report"]), "event_log": str(workspace / "events.jsonl")}
        with _staging_directory(workspace) as staging:
            shutil.copyfile(result.artifacts["model"], staging / "model.onnx")
            shutil.copyfile(result.artifacts["checkpoint"], staging / "checkpoint.pt")
            for name, value in (("card.json", card), ("base-card.json", card),
                                ("report.json", {"hpo": report, "training": card["training"], "evaluation": card["evaluation"]})):
                (staging / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
            token.raise_if_requested("hpo_before_publish")
            if hasattr(journal, "supervised_recheck"):
                journal.supervised_recheck()
            journal.transition("publishing")
            _publish([(staging / "model.onnx", targets["model"]), (staging / "checkpoint.pt", targets["checkpoint"]),
                      (staging / "report.json", targets["report"]), (staging / "base-card.json", targets["base_card"]),
                      (staging / "card.json", workspace / "card.json")], replace(context, cancellation_token=token))
        log.search_progress("completed", selected_trial=selected + 1)
    output = ArtifactRef.from_local_file(f"{runtime.run_id}:{context.node_id}:predictions", targets["model"],
        kind="model", format="onnx", metadata=dict(result.output_artifacts["predictions"].metadata))
    return NodeExecutionResult(metrics=result.metrics, artifacts={key: str(path) for key, path in targets.items()},
                               outputs={"summary": summary}, output_artifacts={"predictions": output})
