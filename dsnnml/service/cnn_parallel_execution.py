"""CPU candidate evaluation for explicit parallel search and audited retries."""

import hashlib
import time
from pathlib import Path

from dsnnml.service.cnn_parallel_journal import ParallelSearchJournal
from dsnnml.training.parallel_hpo import evaluate_parallel_candidates


def _candidate_objective(payload, checkpoint_observer):
    # Match the existing Windows verification import order (REL-02 unresolved).
    import onnx  # noqa: F401

    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.cnn_execution import execute_cnn_field
    from dsnnml.service.node_runner import NodeExecutionContext, NodeRuntimeResources

    context = NodeExecutionContext(component=payload["component"], node_id=payload["node_id"],
        stage_id=payload["stage_id"], execution_fingerprint=payload["fingerprint"],
        inputs={key: ArtifactRef.from_value(value) for key, value in payload["inputs"].items()},
        payload={"parameters": payload["parameters"]},
        runtime=NodeRuntimeResources.from_dict(payload["runtime"]))
    recovery = payload.get("recovery")
    completed, progress = False, None
    if recovery is not None:
        from dsnnml.service.cnn_search_execution import _SearchDeadline
        from dsnnml.service.cnn_search_resume import import_candidate

        completed = recovery["action"] == "reuse"
        progress = tuple(recovery["required_progress"]) if recovery["required_progress"] is not None else None
        import_candidate(Path(recovery["source_attempt"]), recovery["record"], context,
            _SearchDeadline(None, recovery["remaining_seconds"]), require_completed=completed)
        # Let the CNN executor validate and re-save its restored state before
        # observing a generation. Its initial save may retain the same epoch.
    result = execute_cnn_field(context, _selection_only=True, _checkpoint_observer=checkpoint_observer,
        _require_completed=completed, _required_progress=progress)
    return (result.outputs["best_val_loss"], result.outputs["best_epoch"],
            result.outputs["trainable_parameter_count"])


def parallel_search_identity(context):
    """Reuse dataset/environment identity and pin the parallel implementation."""
    from dsnnml.service.cnn_search_resume import search_identity

    identity = search_identity(context)
    identity["contract"] = "cnn-parallel-search-v1"
    files = [Path(__file__), Path(__file__).with_name("cnn_parallel_journal.py"),
        Path(__file__).with_name("cnn_parallel_source.py"), Path(__file__).with_name("cnn_parallel_recovery.py"),
        Path(__file__).with_name("cnn_parallel_delivery.py"),
        Path(__file__).with_name("cnn_parallel_pipeline.py"),
        Path(__file__).with_name("checkpoint_index.py"),
        Path(__file__).with_name("cnn_parallel_supervision.py"),
        Path(__file__).with_name("cnn_parallel_authority.py"),
        Path(__file__).with_name("search_run_authority.py"),
        Path(__file__).with_name("cnn_parallel_commit_window.py"),
        Path(__file__).with_name("cnn_search_numerical.py"),
        Path(__file__).with_name("node_worker.py"),
        Path(__file__).with_name("process_tree.py"),
        Path(__file__).parents[1] / "training/parallel_hpo.py"]
    identity["implementation"].update({path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files})
    return identity


def _prepare_payloads(context, journal, candidates):
    from dsnnml.service.checkpoint_index import CheckpointIndex
    from dsnnml.service.node_runner import NodeRuntimeResources

    # All trial workspaces share this parent index. Establish WAL/schema before
    # any worker can race another first-time initializer. Included in deadline.
    CheckpointIndex(journal.attempt)
    payloads = []
    for item in candidates:
        workspace = journal.attempt / f"trial-{item['trial']:03d}"
        workspace.mkdir()
        runtime = NodeRuntimeResources.from_local_workspace(context.runtime.run_id, workspace,
            device="cpu", metadata={"defer_cnn_checkpoint_cleanup": True})
        payloads.append({"component": context.component, "node_id": context.node_id,
            "stage_id": context.stage_id, "fingerprint": item["execution_fingerprint"],
            "parameters": item["parameters"], "inputs": {key: ref.to_dict() for key, ref in context.inputs.items()},
            "runtime": runtime.to_dict()})
    return payloads


def evaluate_cnn_candidates(context, attempt, *, max_workers=2, source_context=None, ancestor_contexts=None,
                            supervised_sources=None, authority_recheck=None, started_at=None):
    """Evaluate a fresh finite CPU search, preserving all candidate checkpoints.

    Returns (journal, ordered_records); no selection, test evaluation or export.
    source_context is an internal trusted caller input, not Run authorization.
    Retries audit the supplied direct-source chain; the service adapter supplies
    authoritative contexts and rechecks, never external request payloads.
    """
    from dsnnml.domain.cancellation import CancellationRequested

    started_at = time.monotonic() if started_at is None else started_at
    if context.runtime.device != "cpu":
        raise ValueError("parallel CNN candidate evaluation requires explicit cpu")
    source_id = context.runtime.metadata.get("resume_source_run_id")
    if source_id and source_context is None:
        raise ValueError("parallel CNN retry is not wired; refusing fresh fallback")
    if source_context is not None and not source_id:
        raise ValueError("parallel source context requires explicit retry metadata")
    if supervised_sources is not None and source_context is None:
        raise ValueError("parallel supervised budget requires source context")
    plan = None
    if source_context is not None:
        from dsnnml.service.cnn_parallel_recovery import plan_parallel_recovery

        plan = plan_parallel_recovery(context, source_context, ancestor_contexts=ancestor_contexts,
            supervised_sources=supervised_sources)
    journal = ParallelSearchJournal(attempt, context, max_workers=max_workers, started_at=started_at)
    deadline = started_at + context.parameters["hpo"]["timeout_seconds"]
    candidates = journal.state["candidates"]

    def check():
        if context.cancellation_token is not None:
            context.cancellation_token.raise_if_requested("parallel_cnn_candidates")
        if time.monotonic() >= deadline:
            raise TimeoutError("parallel CNN whole-attempt time budget exhausted")

    def record(index, values):
        if authority_recheck is not None:
            authority_recheck()
        check()
        loss, epoch, count = values
        if epoch != int(epoch) or count != int(count):
            raise ValueError("parallel CNN returned noninteger epoch or parameter count")
        if plan is not None and plan["actions"][index]["action"] == "reuse":
            expected = plan["source_candidates"][index]["record"]
            if loss != expected["best_val_loss"] or int(epoch) != expected["best_epoch"]:
                raise ValueError("parallel reused candidate metrics changed")
        journal.complete(index + 1, {"trial": index + 1, "parameters": candidates[index]["parameters"],
            "best_val_loss": loss, "best_epoch": int(epoch), "trainable_parameter_count": int(count)},
            cancellation_token=context.cancellation_token)

    def reserve(index):
        if authority_recheck is not None:
            authority_recheck()
        check()
        journal.reserve(index + 1)

    try:
        check()
        if authority_recheck is not None:
            authority_recheck()
        check()
        journal.bind_identity(parallel_search_identity(context))
        if plan is not None:
            journal.inherit_budget(plan)
            deadline -= plan["prior_elapsed_seconds"]
        check()
        payloads = _prepare_payloads(context, journal, candidates)
        if plan is not None:
            for payload, action, original in zip(payloads, plan["actions"], plan["source_candidates"]):
                if action["action"] != "start":
                    payload["recovery"] = {**action, "source_attempt": plan["source_attempt"],
                        "remaining_seconds": max(0., deadline - time.monotonic()),
                        "record": {"trial": original["trial"], "parameters": original["parameters"],
                                   "checkpoint_pointer": original["checkpoint_pointer"]}}
        check()
        evaluate_parallel_candidates(_candidate_objective, payloads, directions=["minimize"] * 3,
            max_workers=max_workers, timeout_seconds=deadline - time.monotonic(),
            check_cancelled=check, before_start=reserve, record_result=record,
            record_progress=lambda index: journal.record_progress(index + 1),
            record_cleanup=journal.record_worker_exits)
        if parallel_search_identity(context) != journal.state["search_identity"]:
            raise ValueError("parallel search data/environment changed during execution")
        if authority_recheck is not None:
            authority_recheck()
        records = journal.finish("evaluated", check_before_seal=check)
        return journal, records
    except Exception as error:
        try:
            journal.finish("canceled" if isinstance(error, CancellationRequested) else "failed")
        except Exception as journal_error:
            error.parallel_journal_error = str(journal_error)
        raise
