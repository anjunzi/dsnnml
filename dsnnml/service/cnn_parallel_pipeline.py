"""Isolated-node pipeline for explicit CPU parallel CNN search and retries."""

import time
import uuid

from dsnnml.domain.cnn_search import plan_cnn_search


def execute_parallel_search(context, *, max_workers=2):
    """Reserve one fresh Run and evaluate/select/deliver inside its node worker.

    Retry reads the local control plane, never caller-provided source contexts.
    Never reuse an existing attempt or fall back from retry to fresh training.
    """
    started_at = time.monotonic()
    if context.runtime.device != "cpu":
        raise ValueError("parallel node search requires cpu")
    candidates = plan_cnn_search(context.parameters)
    if len(candidates) > 16:
        raise ValueError("parallel node search supports at most 16 candidate evaluations")
    if type(max_workers) is not int or not 1 <= max_workers <= 2:
        raise ValueError("parallel node max_workers must be 1 or 2")
    authority = None
    source_id = context.runtime.metadata.get("resume_source_run_id")
    if source_id:
        from dsnnml.service.cnn_parallel_recovery import prepare_parallel_service_recovery
        from dsnnml.service.order_repository import ReadOnlyRunRepository

        jobs_root = context.runtime.local_workspace().parent
        authority = prepare_parallel_service_recovery(
            ReadOnlyRunRepository(jobs_root / "control_plane.sqlite3"), jobs_root,
            context.runtime.run_id, active_context=context)
    root = context.runtime.local_workspace() / "hpo"
    try:
        root.mkdir()
    except FileExistsError as error:
        raise ValueError("parallel Run already has a search attempt; use a new Run") from error
    # Existing Windows import-order workaround, not a fix for REL-02.
    import onnx  # noqa: F401

    from dsnnml.service.cnn_parallel_delivery import deliver_parallel_candidate
    from dsnnml.service.cnn_parallel_execution import evaluate_cnn_candidates

    options = {}
    recheck = None
    if authority is not None:
        recheck = authority["recheck"]
        options = dict(source_context=authority["contexts"][source_id],
            ancestor_contexts=authority["contexts"], supervised_sources=authority["sources"],
            authority_recheck=recheck)
    journal, _ = evaluate_cnn_candidates(context, root / uuid.uuid4().hex, max_workers=max_workers,
        started_at=started_at, **options)
    return deliver_parallel_candidate(context, journal, authority_recheck=recheck)
