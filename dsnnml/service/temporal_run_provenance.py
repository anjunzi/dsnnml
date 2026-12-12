"""Service-owned temporal Run metadata; no public S3 admission or stop grants."""

import os
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.s3_temporal_pod_recovery import _canonical
from dsnnml.service.s3_temporal_recovery import (
    FIELD,
    PRETRAINING_FIELD,
    TRAINING_FIELD,
    context_for,
)


def prepare_metadata(ctx):
    from dsnnml.service.order_repository import ReadOnlyRunRepository
    from dsnnml.service.pod_process_identity import capture_pod_process

    root = ctx.job_dir
    token = ctx.extra.get("ordinary_launch_token")
    database = root.parent / "control_plane.sqlite3"
    if (root.resolve(strict=True) != root.absolute() or root.name != ctx.job_id
            or type(token) is not dict or set(token) != {"db_path", "run_id", "nonce", "binding"}
            or token["run_id"] != ctx.job_id or Path(token["db_path"]) != database.absolute()
            or database.resolve(strict=True) != database.absolute()):
        raise ValueError("strict temporal Run requires its owned workspace and launch authority")
    repository = ReadOnlyRunRepository(database)
    repository.jobs_dir = root.parent
    record = repository.get_run_with_order(ctx.job_id)
    if (record is None or record["order"] != ctx.extra.get("production_order")
            or _canonical(ctx.extra.get("model_graph")) != _canonical(record["order"]["recipe_snapshot"])):
        raise ValueError("strict temporal Run differs from its immutable order")
    run, order = record["run"], record["order"]
    journal = run.get(authority.FIELD)
    if (ctx.device != "cpu" or run.get("device") != "cpu" or run.get("status") != "running"
            or run.get("execution_mode") != "thread" or run.get(authority.REQUIRED) is not True
            or type(journal) is not dict or journal.get("scope") != authority.SCOPE
            or journal.get("mode") != "thread" or journal.get("contract") != authority.CONTRACT
            or journal.get("returned") is not False or journal.get("owner") != capture_pod_process(os.getpid())
            or journal.get("nonce") != token["nonce"] or journal.get("binding") != token["binding"]
            or journal["binding"] != authority._binding(run, order)
            or ctx.delivery_options != (run.get("delivery_options") or {})):
        raise ValueError("strict temporal Run is not its registered active CPU owner")
    if (ctx.model_path != root / "onnx/blackbox_step.onnx" or ctx.card_path != root / "card.json"
            or ctx.events_path != root / "events.jsonl"):
        raise ValueError("strict temporal Run requires its fixed delivery paths")
    source = run.get("source_job_id")
    if source is not None and (type(source) is not str or source == ctx.job_id):
        raise ValueError("strict temporal Run source is invalid")
    expected_sources = [(source, root.parent / source)] if source else []
    expected_stages = [(source, root.parent / source / "stages")] if source else []
    if (list(ctx.extra.get("run_resume_sources") or []) != expected_sources
            or list(ctx.extra.get("stage_restore_sources") or []) != expected_stages):
        raise ValueError("strict temporal Run source differs from its registered direct parent")
    for key in (FIELD, TRAINING_FIELD, PRETRAINING_FIELD):
        if key in ctx.extra and _canonical(ctx.extra[key]) != _canonical(run.get(key)):
            raise ValueError("strict temporal Run supplied observation differs from registration")
    guard = authority.require_dispatch(repository, ctx.job_id)
    context = context_for(order, root.parent, ctx.job_id,
        source_claim=run.get(TRAINING_FIELD), pretraining_claim=run.get(PRETRAINING_FIELD))
    metadata = deepcopy(context.runtime.metadata)
    if source:
        metadata["resume_source_run_id"] = source
    if repository.get_run_with_order(ctx.job_id) != record:
        raise ValueError("strict temporal Run changed while preparing its execution metadata")
    header = deepcopy({key: value for key, value in journal.items() if key != "processes"})
    if "temporal_import" in header:
        from dsnnml.service.temporal_import_observation import validate_journal

        if validate_journal(run, journal) != "declared":
            raise ValueError("strict temporal Run import already started before metadata binding")
        # Pin the sole permitted transition, rather than dropping mutable
        # import evidence from final checks. Identity/claim fields stay exact.
        header["temporal_import"]["state"] = "completed"

    def final_check():
        if ctx.cancellation_token is not None:
            ctx.cancellation_token.raise_if_requested("temporal_run_delivery")
        if guard is not None:
            guard["recheck"]()
        latest = repository.get_run_with_order(ctx.job_id)
        active = latest["run"] if latest is not None else {}
        observed = active.get(authority.FIELD)
        if (latest is None or latest["order"] != order or active.get("status") != "running"
                or active.get(authority.REQUIRED) is not True or type(observed) is not dict
                or {key: value for key, value in observed.items() if key != "processes"} != header
                or authority._binding(active, latest["order"]) != token["binding"]
                or capture_pod_process(os.getpid()) != header["owner"]
                or type(observed.get("processes")) is not dict or not observed["processes"]
                or any(entry.get("state") != "stopped" or entry.get("role") != "node"
                       or authority._status(entry.get("process")) != "stopped"
                       for entry in observed["processes"].values())):
            raise ValueError("strict temporal Run changed or has an unstopped invocation at delivery")
        if ctx.cancellation_token is not None:
            ctx.cancellation_token.raise_if_requested("temporal_run_delivery_verified")

    return metadata, final_check


def pin_delivery_inputs(ctx, metadata, upstream):
    """Pin bytes BEFORE dispatch; a successful real decoder supplies semantics.

    These observations are not numerical reports or recovery permissions. The
    final check requires the exact decoder invocation to have stopped, then
    compares the same input bytes through the outer Run/card finalization.
    """
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.domain.temporal_geometry import MAX_TEMPORAL_BYTES
    from dsnnml.inference.storage_scope import require_independent_path
    from dsnnml.service.checkpoint_integrity import checkpoint_identity
    from dsnnml.service.s3_temporal_pod_recovery import read_stage_files, read_temporal_artifact
    from dsnnml.service.temporal_checkpoint_provenance import (
        _checked_checkpoint,
        require_committed_files,
    )
    from dsnnml.service.temporal_checkpoint_validation import inspection_body
    from dsnnml.service.temporal_delivery_provenance import _stopped, _training_stage
    from dsnnml.training.temporal_field_artifact import MAX_ARTIFACT_BYTES

    root, order = ctx.job_dir, ctx.extra["production_order"]
    pod = context_for(order, root.parent, ctx.job_id)
    _, store, projection = read_stage_files(pod, root / "stages", ctx.job_id)
    network = context_for(order, root.parent, ctx.job_id, component="LSTMBlackbox",
        upstream=projection.output_artifacts["coefficients"], source_claim=metadata.get(TRAINING_FIELD),
        pretraining_claim=metadata.get(PRETRAINING_FIELD))
    runtime = replace(network.runtime, metadata=dict(metadata,
        ordinary_launch_token=ctx.extra["ordinary_launch_token"], executor="node_process"))
    network = replace(network, runtime=runtime)
    decoder = context_for(order, root.parent, ctx.job_id, component="PODDecoder", upstream=upstream,
        source_claim=metadata.get(TRAINING_FIELD), pretraining_claim=metadata.get(PRETRAINING_FIELD))
    decoder = replace(decoder, runtime=replace(runtime, metadata=dict(runtime.metadata, production_order=order)))
    checkpoint_root = root / "checkpoints/in_progress"
    stem, _ = checkpoint_identity(network.component, network.node_id, network.execution_fingerprint)

    def check(point):
        if ctx.cancellation_token is not None:
            ctx.cancellation_token.raise_if_requested(point)

    def observe():
        check("temporal_run_input_observation")
        before = inspection_body(network)
        used = 0

        def consume(amount):
            nonlocal used
            used += amount
            check("temporal_run_checkpoint_read")
            if used > MAX_ARTIFACT_BYTES + 1:
                raise ValueError("temporal Run checkpoint read exceeds budget")

        path, manifest, status = _checked_checkpoint(network, checkpoint_root, consume)
        check("temporal_run_checkpoint_read_complete")
        if path is None or status != "files_verified":
            raise ValueError("temporal Run checkpoint files are invalid")
        require_committed_files(checkpoint_root, stem, {stem + "-resume.json", path.name}, check,
                                read_guard=require_independent_path)
        pod_claim = read_stage_files(pod, root / "stages", ctx.job_id)[0]
        training = _training_stage(network, store, upstream)
        read_temporal_artifact(ArtifactRef.from_value(metadata["source_artifact"]), MAX_TEMPORAL_BYTES)
        if inspection_body(network) != before:
            raise ValueError("temporal Run checkpoint changed during byte observation")
        check("temporal_run_input_observed")
        return before, manifest, pod_claim, training

    pinned = observe()

    def final_check():
        from dsnnml.service.order_repository import ReadOnlyRunRepository

        repository = ReadOnlyRunRepository(root.parent / "control_plane.sqlite3")
        current = repository.get_run_with_order(ctx.job_id)
        _stopped(current["run"][authority.FIELD], decoder)
        if observe() != pinned:
            raise ValueError("temporal Run delivery inputs changed after the pinned decoder invocation")

    return final_check


def pin_delivery_output(ctx, result):
    """Keep the actual decoder's returned ONNX digest through outer card writes."""
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.s3_temporal_pod_recovery import read_temporal_artifact
    from dsnnml.training.temporal_field_artifact import MAX_ARTIFACT_BYTES

    node_id = ctx.extra["production_order"]["recipe_snapshot"]["output_node"]
    if (result.cache_hit or result.component != "PODDecoder" or result.node_id != node_id
            or set(result.output_artifacts) != {"reconstructed_field"}
            or result.artifacts.get("model") != str(ctx.model_path)):
        raise ValueError("strict temporal delivery requires its actual decoder output")
    reference = ArtifactRef.from_value(deepcopy(result.output_artifacts["reconstructed_field"].to_dict()))
    if (reference.artifact_id != f"{ctx.job_id}:{node_id}:reconstructed_field"
            or reference.kind != "model" or reference.format != "onnx"
            or reference.local_path(verify_checksum=False) != ctx.model_path):
        raise ValueError("strict temporal output differs from its fixed Run model")

    def final_check():
        if ctx.cancellation_token is not None:
            ctx.cancellation_token.raise_if_requested("temporal_run_output_check")
        read_temporal_artifact(reference, MAX_ARTIFACT_BYTES)
        if ctx.cancellation_token is not None:
            ctx.cancellation_token.raise_if_requested("temporal_run_output_verified")

    final_check()
    return final_check
