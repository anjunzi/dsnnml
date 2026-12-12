"""Bind strict temporal delivery to its stopped training and complete ancestry.

Runs inside the already supervised decoder worker. Numerical checkpoint checks
run once; final checks reuse only the same observation and re-read pinned bytes.
No checkpoint update, training, stop grant or public admission lives here.
"""

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

from dsnnml.inference.storage_scope import require_independent_path
from dsnnml.service.s3_temporal_pod_recovery import (
    _bytes,
    _canonical,
    read_stage_files,
    stage_files_valid,
)


def _request(context):
    from dsnnml.service.node_runner import NodeExecutionRequest

    return NodeExecutionRequest(request_id=f"{context.runtime.run_id}:{context.stage_id}:{context.node_id}",
                                envelope=context.envelope, runtime=context.runtime)


def _stopped(journal, context):
    from dsnnml.service import ordinary_process_authority as authority

    request = _request(context)
    entry = journal["processes"].get(request.request_id)
    if (type(entry) is not dict or entry.get("state") != "stopped" or entry.get("role") != "node"
            or entry.get("node_id") != context.node_id
            or entry.get("request_sha256") != hashlib.sha256(request.to_json().encode()).hexdigest()
            or authority._status(entry.get("process")) != "stopped"):
        raise ValueError("temporal delivery requires its recorded, stopped upstream invocation")


def _training_stage(context, store, upstream):
    from dsnnml.service.node_runner import NodeExecutionResult

    raw = _bytes(store._path(context), 1024 * 1024)
    manifest = json.loads(raw)
    expected = {"status": "succeeded", "stage_id": context.stage_id, "node_id": context.node_id,
                "component": context.component, "execution_fingerprint": context.execution_fingerprint,
                "cache_reusable": False, "inputs": store._inputs(context),
                "execution_envelope": context.envelope.to_dict(),
                "execution_runtime": {"run_id": context.runtime.run_id, "device": "cpu", "executor": "node_process"}}
    if (type(manifest) is not dict or "cache_origin" in manifest
            or any(_canonical(manifest.get(key)) != _canonical(value) for key, value in expected.items())
            or any(type(manifest.get(key)) is not dict for key in ("metrics", "outputs", "output_artifacts"))
            or not stage_files_valid(store, manifest)):
        raise ValueError("temporal delivery training stage identity or files differ")
    result = NodeExecutionResult(metrics=manifest["metrics"], artifacts=manifest["artifacts"],
        outputs=manifest["outputs"], output_artifacts=store._output_artifacts_from_manifest(manifest["output_artifacts"]))
    if (set(result.output_artifacts) != {"predicted_coefficients"}
            or not store._lineage_state_is_supported(context, result)
            or _canonical(result.output_artifacts["predicted_coefficients"].to_dict()) != _canonical(upstream.to_dict())
            or upstream.artifact_id != f"{context.runtime.run_id}:{context.node_id}:predicted_coefficients"
            or _bytes(store._path(context), 1024 * 1024) != raw):
        raise ValueError("temporal delivery input differs from its completed training stage")
    return raw


def prepare_delivery(context):
    from dsnnml.service import ordinary_process_authority as authority
    from dsnnml.service.order_repository import ReadOnlyRunRepository
    from dsnnml.service.pod_process_identity import capture_pod_process
    from dsnnml.service.s3_temporal_recovery import (
        FIELD,
        PRETRAINING_FIELD,
        TRAINING_FIELD,
        context_for,
    )
    from dsnnml.service.temporal_checkpoint_validation import (
        inspect_worker_body,
        inspection_body,
        verify_worker_report,
    )
    from dsnnml.service.temporal_field_execution import _cancel
    from dsnnml.training.temporal_field_artifact import _load_payload

    runtime = context.runtime
    metadata = runtime.metadata
    token = metadata.get("ordinary_launch_token")
    if (context.component != "PODDecoder" or metadata.get("s3_strict_resume") is not True or runtime.device != "cpu"
            or type(token) is not dict or set(token) != {"db_path", "run_id", "nonce", "binding"}
            or token["run_id"] != runtime.run_id):
        raise ValueError("temporal delivery requires an enrolled strict CPU decoder")
    root = runtime.local_workspace()
    db = root.parent / "control_plane.sqlite3"
    if (root.resolve() != root.absolute() or root.name != runtime.run_id
            or Path(token["db_path"]) != db.absolute() or db.resolve(strict=True) != db.absolute()):
        raise ValueError("temporal delivery workspace or authority path differs")
    repository = ReadOnlyRunRepository(db)
    repository.jobs_dir = root.parent
    current = repository.get_run_with_order(runtime.run_id)
    run, order = current["run"], current["order"]
    journal = run.get(authority.FIELD)
    source = run.get("source_job_id")
    if source is not None and type(source) is not str:
        raise ValueError("temporal delivery registered source is invalid")
    if source == "":
        source = None  # The original root-Run convention, not false/zero coercion.
    if (run.get("status") != "running" or run.get("execution_mode") != "thread" or run.get("device") != "cpu"
            or metadata.get("resume_source_run_id") != source
            or run.get(authority.REQUIRED) is not True or type(journal) is not dict
            or journal.get("scope") != authority.SCOPE or journal.get("mode") != "thread"
            or journal.get("contract") != authority.CONTRACT or journal.get("returned") is not False
            or authority._status(journal.get("owner")) != "running"
            or journal.get("nonce") != token["nonce"] or journal.get("binding") != token["binding"]
            or journal["binding"] != authority._binding(run, order)):
        raise ValueError("temporal delivery active Run differs from its registered source")
    request = _request(context)
    entry = journal["processes"].get(request.request_id)
    actor = capture_pod_process(os.getpid())
    if (type(entry) is not dict or entry.get("state") != "bound" or entry.get("role") != "node"
            or entry.get("node_id") != context.node_id or entry.get("process") != actor
            or entry.get("request_sha256") != hashlib.sha256(request.to_json().encode()).hexdigest()):
        raise ValueError("temporal delivery caller is not its recorded active decoder")
    expected = context_for(order, root.parent, runtime.run_id, component="PODDecoder",
        upstream=context.inputs["coefficients"], source_claim=run.get(TRAINING_FIELD),
        pretraining_claim=run.get(PRETRAINING_FIELD))
    expected_metadata = dict(expected.runtime.metadata, ordinary_launch_token=token, executor="node_process")
    if "production_order" in metadata:
        expected_metadata["production_order"] = order
    if source:
        expected_metadata["resume_source_run_id"] = source
    if (_canonical(expected.envelope.to_dict()) != _canonical(context.envelope.to_dict())
            or _canonical(expected_metadata) != _canonical(metadata)):
        raise ValueError("temporal delivery request differs from its immutable order")
    # The order was checked above and belongs only to the decoder invocation.
    # Reconstruct the ACTUAL upstream requests, not this enriched decoder request.
    upstream_runtime = replace(runtime, metadata={k: v for k, v in metadata.items() if k != "production_order"})
    from dsnnml.service.temporal_node_inspection import inspect_ancestors

    # Only reached after this decoder's actual PID/request/Run was verified.
    guard = authority.require_dispatch(repository, runtime.run_id,
        _temporal_inspector=lambda body: inspect_ancestors(context, body),
        _temporal_ready_inspector=lambda body: inspect_ancestors(context, body, ready=True))
    pod = context_for(order, root.parent, runtime.run_id)
    pod_claim, store, pod_result = read_stage_files(pod, root / "stages", runtime.run_id)
    from dsnnml.service.temporal_import_observation import completed_basis

    basis = completed_basis(run[PRETRAINING_FIELD]) if PRETRAINING_FIELD in run else None
    if FIELD in run:
        origin = pod_result.restored_manifest.get("cache_origin", {}).get("temporal_pod_stage")
        if _canonical(origin) != _canonical(run[FIELD]):
            raise ValueError("temporal delivery POD import differs from admitted direct source")
    elif basis is not None:
        origin = pod_result.restored_manifest.get("cache_origin", {}).get("temporal_pod_stage")
        if (f"{runtime.run_id}:{pod.stage_id}:{pod.node_id}" in journal["processes"]
                or _canonical(origin) != _canonical(basis)):
            raise ValueError("temporal delivery must retain its admitted completed POD without refitting")
    else:
        _stopped(journal, replace(pod, runtime=upstream_runtime))
        if "cache_origin" in pod_result.restored_manifest:
            raise ValueError("temporal delivery cannot substitute an imported POD")
    network = context_for(order, root.parent, runtime.run_id, component="LSTMBlackbox",
        upstream=pod_result.output_artifacts["coefficients"], source_claim=run.get(TRAINING_FIELD),
        pretraining_claim=run.get(PRETRAINING_FIELD))
    network = replace(network, runtime=upstream_runtime)
    _stopped(journal, network)
    stage_bytes = _training_stage(network, store, context.inputs["coefficients"])
    body = inspection_body(network)
    # The decoder is already an isolated, deadline-bound numerical worker.
    # Do not create another worker, or repeat numerical validation at each write.
    report = inspect_worker_body(body)
    progress = root / "checkpoints/in_progress" / report["checkpoint_file"]
    require_independent_path(progress)
    try:
        payload = _load_payload(progress, report["checkpoint_sha256"])
    finally:
        require_independent_path(progress)
    state = payload["ordinary_state"]
    if report["completed_epoch"] != state["context"]["budget"]["epochs"] or report["completed_batches"] != 0:
        raise ValueError("temporal delivery requires a complete training budget")
    inherited = run.get(TRAINING_FIELD) or {}
    resumed_epoch, resumed_batch = inherited.get("completed_epoch", 0), inherited.get("completed_batches", 0)
    expected_progress = {"resume_supported": True, "resumed_from_epoch": resumed_epoch,
        "resumed_from_batch": resumed_batch,
        "checkpoint_interval_batches": network.parameters.get("checkpoint_interval_batches", 0),
        "resume_source_job_id": inherited.get("run_id", source) if resumed_epoch or resumed_batch else "",
        **({"pretraining_source_job_id": source} if PRETRAINING_FIELD in run else {})}
    if _canonical(context.inputs["coefficients"].metadata.get("ordinary_progress")) != _canonical(expected_progress):
        raise ValueError("temporal delivery progress differs from its registered training source")

    def recheck(fit=None):
        _cancel(context, "temporal_delivery_source_check")
        if guard is not None:
            guard["recheck"]()
        verify_worker_report(body, report)
        if (_canonical(read_stage_files(pod, root / "stages", runtime.run_id)[0]) != _canonical(pod_claim)
                or _training_stage(network, store, context.inputs["coefficients"]) != stage_bytes):
            raise ValueError("temporal delivery upstream changed after verification")
        _stopped(journal, network)
        if (repository.get_run_with_order(runtime.run_id) != current
                or authority._status(journal["owner"]) != "running" or capture_pod_process(os.getpid()) != actor):
            raise ValueError("temporal delivery Run changed during verification")
        if fit is not None:
            import torch

            actual, best = fit.model.state_dict(), state["best_state_dict"]
            if (fit.source_identity != report["source_identity"] or fit.basis_identity != report["basis_identity"]
                    or fit.best_epoch != state["best_epoch"] or _canonical(fit.history) != _canonical(state["history"])
                    or _canonical(fit.pod_report) != _canonical(state["context"]["pod_report"])
                    or set(actual) != set(best) or any(not torch.equal(actual[name].detach().cpu(), best[name]) for name in best)):
                raise ValueError("temporal delivery model differs from its committed best checkpoint")
        _cancel(context, "temporal_delivery_source_verified")

    # The first fit-bound recheck is performed immediately before export by
    # _deliver. Do not duplicate that full ancestry scan before loading the
    # already-validated model; no delivery output is committed in between.
    return recheck
