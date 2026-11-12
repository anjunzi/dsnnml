"""Read-only numerical TPE selection evidence, never delivery authorization."""

from dataclasses import replace

from dsnnml.service.cnn_execution import _parameters
from dsnnml.service.cnn_search_evidence import checkpoint_snapshot
from dsnnml.service.node_runner import NodeRuntimeResources
from dsnnml.service.tpe_cnn_evidence import candidate_fingerprint, cnn_progress
from dsnnml.service.tpe_cnn_execution import _Deadline, _with_parameters, tpe_search_identity
from dsnnml.service.tpe_journal import TPEProposalJournal
from dsnnml.training.tpe_replay import next_tpe_event


def inspect_tpe_selection(context, spec, *, expected_journal_sha256,
                          timeout_seconds=120, max_reserved_epochs=256):
    """Verify every completed candidate and choose validation minimum/first tie.

    The owner supplies its pinned journal and trusted base context. Both fresh
    and inherited journals retain original proposal numbers (duplicates create
    gaps). No repository state, terminal receipt or dispatch permission is
    inferred here. The caller must charge inspection time to its cumulative
    budget and revalidate authority before any separate delivery operation.
    """
    if isinstance(spec, dict) and spec.get("version") == "finite-tpe-multi-objective-replay-v1":
        raise ValueError("multi-objective TPE requires dedicated numerical selection evidence")
    return _inspect_selection(context, spec, expected_journal_sha256=expected_journal_sha256,
                              timeout_seconds=timeout_seconds, max_reserved_epochs=max_reserved_epochs,
                              multi=False)


def inspect_tpe_multi_selection(context, spec, *, expected_journal_sha256,
                                timeout_seconds=120, max_reserved_epochs=256):
    """Authenticate all vector candidates; a report still grants no delivery permission."""
    if not isinstance(spec, dict) or spec.get("version") != "finite-tpe-multi-objective-replay-v1":
        raise ValueError("numerical vector selection requires multi-objective TPE")
    return _inspect_selection(context, spec, expected_journal_sha256=expected_journal_sha256,
                              timeout_seconds=timeout_seconds, max_reserved_epochs=max_reserved_epochs,
                              multi=True)


def _inspect_selection(context, spec, *, expected_journal_sha256,
                       timeout_seconds, max_reserved_epochs, multi):
    if type(timeout_seconds) not in (int, float) or not 1 <= timeout_seconds <= 3600:
        raise ValueError("invalid TPE selection timeout")
    token = _Deadline(timeout_seconds, context.cancellation_token)
    context = replace(context, cancellation_token=token)
    identity, _ = tpe_search_identity(context, spec, timeout_seconds, max_reserved_epochs)
    root = context.runtime.local_workspace() / "tpe"
    journal = TPEProposalJournal(root / "journal", identity)
    before = journal.read()
    if before["sha256"] != expected_journal_sha256:
        raise ValueError("TPE selection journal differs from owner pin")
    state = before["state"]
    if state["spec"] != spec or state["epoch_budget"]["limit"] != max_reserved_epochs:
        raise ValueError("TPE selection specification differs from current order")
    if next_tpe_event(spec, state["history"], cancellation_token=token)["status"] != "complete":
        raise ValueError("TPE selection requires a complete search")
    base = _parameters(context)
    verified = []
    for receipt in state["receipts"]:
        token.raise_if_requested("tpe_selection_candidate")
        number = receipt["record"]["trial"]
        event = state["history"][number - 1]
        parameters = _parameters(_with_parameters(context, {**base, **event["params"]}))
        if parameters != receipt["record"]["parameters"]:
            raise ValueError("TPE selected candidate differs from base parameters")
        fingerprint = candidate_fingerprint(identity, event, parameters)
        trial = _with_parameters(context, parameters)
        trial = replace(trial, execution_fingerprint=fingerprint,
                        envelope=replace(trial.envelope, execution_fingerprint=fingerprint) if trial.envelope else None,
                        runtime=NodeRuntimeResources.from_local_workspace(context.runtime.run_id,
                            root / f"trial-{number:03d}", device="cpu",
                            metadata={"defer_cnn_checkpoint_cleanup": True}))
        actual = cnn_progress(identity, {**event, "kind": "pending", "value": None}, trial, root,
                              expected=receipt["checkpoint"])
        progress = actual["progress"]
        if (progress["completed_epoch"] != parameters["epochs"]
                or progress["best_epoch"] != receipt["record"]["best_epoch"]
                or progress["best_val_loss"] != receipt["record"]["best_val_loss"]):
            raise ValueError("TPE completion differs from committed observation")
        if multi and progress["trainable_parameter_count"] != receipt["record"]["trainable_parameter_count"]:
            raise ValueError("TPE parameter-count observation differs from actual model")
        verified.append(receipt)
    if len(verified) != spec["max_trials"]:
        raise ValueError("TPE selection requires every unique candidate receipt")
    ranking = None
    if multi:
        from dsnnml.training.tpe_multi_selection import summarize_tpe_multi_objective

        ranking = summarize_tpe_multi_objective(spec, state["history"], cancellation_token=token)
        selected = next(item for item in verified if item["record"]["trial"] == ranking["selected_trial"])
    else:
        selected = min(verified, key=lambda item: (item["record"]["best_val_loss"], item["record"]["trial"]))
    for receipt in verified:
        record = receipt["record"]
        checkpoint_snapshot(root, record["trial"], context.component, context.node_id,
                            record["parameters"]["epochs"], expected=receipt["checkpoint"],
                            cancellation_token=token, require_completed=True)
    current_identity, _ = tpe_search_identity(context, spec, timeout_seconds, max_reserved_epochs)
    if current_identity != identity or journal.read() != before:
        raise ValueError("TPE selection evidence changed during inspection")
    token.raise_if_requested("tpe_selection_complete")
    if multi:
        return {**ranking, "version": "tpe-multi-selection-evidence-v1", "identity": identity,
                "journal_sha256": before["sha256"], "selected_receipt": selected,
                "verified_trials": [item["record"]["trial"] for item in verified],
                "verification_elapsed_seconds": token.elapsed(), "test_used_for_selection": False,
                "numerical_evidence_verified": True, "delivery_authorized": False}
    return {"version": "tpe-selection-evidence-v1", "identity": identity,
            "journal_sha256": before["sha256"], "selected_trial": selected["record"]["trial"],
            "selection_value": selected["record"]["best_val_loss"], "selected_receipt": selected,
            "objective": "validation_standardized_mse", "tie_break": "earliest_proposal",
            "verified_trials": [item["record"]["trial"] for item in verified],
            "verification_elapsed_seconds": token.elapsed(), "test_used_for_selection": False,
            "training_performed": False, "delivery_authorized": False}
