"""Verified completed-candidate selection/export for parallel CNN searches."""

import json
import shutil
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.cnn_execution import _publish, _staging_directory, execute_cnn_field
from dsnnml.service.cnn_parallel_execution import parallel_search_identity
from dsnnml.service.cnn_search_execution import _SearchDeadline
from dsnnml.service.cnn_search_selection import select_cnn_search
from dsnnml.service.node_runner import NodeExecutionResult, NodeRuntimeResources


def deliver_parallel_candidate(context, journal, *, authority_recheck=None):
    """Verify all candidates, export only the selected completed checkpoint."""
    from dsnnml.domain.cancellation import CancellationRequested

    journal.delivery_transition("delivering")
    try:
        result = _deliver_parallel_candidate(context, journal, authority_recheck=authority_recheck)
        journal.delivery_transition("delivered")
        return result
    except Exception as error:
        try:
            journal.delivery_transition("canceled" if isinstance(error, CancellationRequested) else "failed")
        except Exception as journal_error:
            error.parallel_journal_error = str(journal_error)
        raise


def _deliver_parallel_candidate(context, journal, *, authority_recheck=None):
    state = journal.state
    token = _SearchDeadline(context.cancellation_token, context.parameters["hpo"]["timeout_seconds"])
    token.deadline -= state["elapsed_seconds"]
    if (state["phase"] != "delivering" or state["run_id"] != context.runtime.run_id
            or state["parameters"] != context.parameters
            or state["search_identity"] != parallel_search_identity(context)
            or state["worker_exits"] is None
            or sorted(item["candidate"] for item in state["worker_exits"]) != list(range(len(state["candidates"])))):
        raise ValueError("parallel delivery requires matching evaluated search and stopped candidates")
    token.raise_if_requested("parallel_before_selection")
    if authority_recheck is not None:
        authority_recheck()
    records = journal.verified_records(token)
    selected, selection = select_cnn_search(context.parameters, records)
    candidate = state["candidates"][selected]
    parameters = candidate["parameters"]
    runtime = NodeRuntimeResources.from_local_workspace(context.runtime.run_id,
        journal.attempt / f"trial-{selected + 1:03d}", device="cpu",
        metadata={"defer_cnn_checkpoint_cleanup": True})
    trial = replace(context, runtime=runtime, execution_fingerprint=candidate["execution_fingerprint"],
        cancellation_token=token, payload={"parameters": parameters},
        envelope=replace(context.envelope, parameters=parameters,
            execution_fingerprint=candidate["execution_fingerprint"]) if context.envelope else None)
    result = execute_cnn_field(trial, _require_completed=True)
    summary = result.outputs["summary"]
    if (summary["resumed_from_epoch"] != parameters.get("epochs", 20)
            or summary["best_val_loss"] != records[selected]["best_val_loss"]):
        raise ValueError("parallel delivery changed the selected checkpoint or metric")
    inherited = state["inherited_budget"]
    recovery = {"mode": "retry" if inherited is not None else "fresh",
        "source_run_id": inherited["source_run_id"] if inherited is not None else None,
        "prior_reserved_epochs": inherited["prior_reserved_epochs"] if inherited is not None else 0,
        "prior_elapsed_seconds": inherited["prior_elapsed_seconds"] if inherited is not None else 0.,
        "actions": deepcopy(inherited["actions"]) if inherited is not None else [
            {"trial": item["trial"], "action": "start", "required_progress": None,
             "additional_reserved_epochs": item["parameters"].get("epochs", 20)} for item in state["candidates"]]}
    report = {"schema_version": "1.1", "strategy": "parallel_seeded_finite_candidates",
        "trials": records, "selected_trial": selected + 1, "test_used_for_selection": False,
        "max_workers": state["max_workers"], "reserved_epochs": state["reserved_epochs"],
        "recovery": recovery, **selection, "execution_mode": "parallel"}
    workspace = context.runtime.local_workspace()
    targets = {"model": workspace / "onnx/blackbox_step.onnx", "checkpoint": workspace / "cnn/cnn_field.pt",
               "report": workspace / "cnn/report.json", "base_card": workspace / "cnn/card.json"}
    summary = {**summary, "hpo": report, "search_recovery": deepcopy(recovery),
               "onnx_step_model": str(targets["model"])}
    card = json.loads(Path(result.artifacts["base_card"]).read_text(encoding="utf-8"))
    card["training"]["hpo"] = report
    card["artifacts"].update(onnx_step_model=str(targets["model"]), checkpoint=str(targets["checkpoint"]),
                             report=str(targets["report"]))
    with _staging_directory(workspace) as staging:
        shutil.copyfile(result.artifacts["model"], staging / "model.onnx")
        shutil.copyfile(result.artifacts["checkpoint"], staging / "model.pt")
        for name, value in (("report.json", {"hpo": report, "training": card["training"], "evaluation": card["evaluation"]}),
                            ("card.json", card), ("base-card.json", card)):
            (staging / name).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        journal.verified_records(token)
        if parallel_search_identity(context) != state["search_identity"]:
            raise ValueError("parallel delivery identity changed")
        if authority_recheck is not None:
            authority_recheck()
        token.raise_if_requested("parallel_before_publish")
        _publish([(staging / "model.onnx", targets["model"]), (staging / "model.pt", targets["checkpoint"]),
            (staging / "report.json", targets["report"]), (staging / "base-card.json", targets["base_card"]),
            (staging / "card.json", workspace / "card.json")], replace(context, cancellation_token=token))
    artifact = ArtifactRef.from_local_file(f"{context.runtime.run_id}:{context.node_id}:predictions", targets["model"],
        kind="model", format="onnx", metadata=dict(result.output_artifacts["predictions"].metadata))
    return NodeExecutionResult(metrics=result.metrics, artifacts={name: str(path) for name, path in targets.items()},
                               outputs={"summary": summary}, output_artifacts={"predictions": artifact})
