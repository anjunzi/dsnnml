"""Execute an admitted unstarted phase without erasing its failed Run source."""

import hashlib
import os
from pathlib import Path

from dsnnml.service.s3_temporal_pod_recovery import _canonical
from dsnnml.service.temporal_pretraining_observation import FIELD, _empty_owned


def require_pretraining(context, *, clean_pod=False, before_launch=False):
    """Read-only checks at the actual recorded node, not a caller-supplied grant."""
    from dsnnml.service import ordinary_process_authority as authority
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.order_repository import ReadOnlyRunRepository
    from dsnnml.service.pod_process_identity import capture_pod_process
    from dsnnml.service.s3_temporal_recovery import context_for

    runtime = context.runtime
    metadata = runtime.metadata
    token = metadata.get("ordinary_launch_token")
    source_id = metadata.get("resume_source_run_id")
    if (metadata.get("s3_strict_resume") is not True or runtime.device != "cpu"
            or context.component not in {"PODReducer", "LSTMBlackbox"}
            or type(metadata.get(FIELD)) is not dict or type(token) is not dict
            or set(token) != {"db_path", "run_id", "nonce", "binding"}
            or token["run_id"] != runtime.run_id or not source_id or source_id == runtime.run_id):
        raise ValueError("temporal pretraining requires an enrolled strict CPU node and explicit source")
    root = runtime.local_workspace()
    db = root.parent / "control_plane.sqlite3"
    if (root.resolve() != root.absolute() or root.name != runtime.run_id
            or Path(token["db_path"]) != db.absolute() or db.resolve(strict=True) != db.absolute()):
        raise ValueError("temporal pretraining workspace or authority path differs")
    repository = ReadOnlyRunRepository(db)
    repository.jobs_dir = root.parent
    current = repository.get_run_with_order(runtime.run_id)
    run, order = current["run"], current["order"]
    journal = run.get(authority.FIELD)
    if (run.get("status") != "running" or run.get("execution_mode") != "thread" or run.get("device") != "cpu"
            or run.get("source_job_id") != source_id or _canonical(run.get(FIELD)) != _canonical(metadata[FIELD])
            or run.get(authority.REQUIRED) is not True or type(journal) is not dict
            or journal.get("scope") != authority.SCOPE or journal.get("mode") != "thread"
            or journal.get("contract") != authority.CONTRACT or journal.get("returned") is not False
            or authority._status(journal.get("owner")) != "running"
            or journal.get("nonce") != token["nonce"] or journal.get("binding") != token["binding"]
            or journal["binding"] != authority._binding(run, order)):
        raise ValueError("temporal pretraining active invocation differs from registered source")
    request_id = f"{runtime.run_id}:{context.stage_id}:{context.node_id}"
    request = NodeExecutionRequest(request_id=request_id, envelope=context.envelope, runtime=runtime)
    entry = journal["processes"].get(request_id)
    actor = capture_pod_process(os.getpid())
    if before_launch:
        if context.component != "PODReducer" or entry is not None or actor != journal["owner"]:
            raise ValueError("temporal pretraining preparation is not its unused owner invocation")
    elif (type(entry) is not dict or entry.get("state") != "bound" or entry.get("role") != "node"
            or entry.get("node_id") != context.node_id
            or entry.get("request_sha256") != hashlib.sha256(request.to_json().encode()).hexdigest()
            or entry.get("process") != actor):
        raise ValueError("temporal pretraining caller is not the recorded active node")
    upstream = context.inputs.get("coefficients") if context.component == "LSTMBlackbox" else None
    expected = context_for(order, root.parent, runtime.run_id, component=context.component, upstream=upstream)
    expected_metadata = dict(expected.runtime.metadata, resume_source_run_id=source_id,
        ordinary_launch_token=token, executor="node_process", **{FIELD: run[FIELD]})
    if (_canonical(expected.envelope.to_dict()) != _canonical(context.envelope.to_dict())
            or _canonical(expected_metadata) != _canonical(metadata)):
        raise ValueError("temporal pretraining node request differs from its immutable order")
    authority.require_dispatch(repository, runtime.run_id)
    if context.component == "LSTMBlackbox":
        from dsnnml.service.s3_temporal_pod_recovery import read_stage_files
        from dsnnml.service.temporal_import_observation import completed_basis

        pod = context_for(order, root.parent, runtime.run_id)
        pod_entry = journal["processes"].get(f"{runtime.run_id}:{pod.stage_id}:{pod.node_id}")
        _, _, result = read_stage_files(pod, root / "stages", runtime.run_id)
        basis = completed_basis(run[FIELD])
        if basis is not None:
            origin = result.restored_manifest.get("cache_origin", {}).get("temporal_pod_stage")
            if pod_entry is not None or _canonical(origin) != _canonical(basis):
                raise ValueError("temporal pretraining requires its admitted imported POD without refitting")
        elif (type(pod_entry) is not dict or pod_entry.get("state") != "stopped"
                or authority._status(pod_entry.get("process")) != "stopped"
                or "cache_origin" in result.restored_manifest):
            raise ValueError("temporal pretraining requires its own completed, stopped POD node")
        if _canonical(result.output_artifacts["coefficients"].to_dict()) != _canonical(upstream.to_dict()):
            raise ValueError("temporal pretraining upstream differs from its completed POD stage")
    elif clean_pod:
        for node in order["recipe_snapshot"]["nodes"]:
            _empty_owned(root / "temporal" / hashlib.sha256(node["node_id"].encode()).hexdigest()[:24])
        _empty_owned(root / "checkpoints/in_progress")
    if repository.get_run_with_order(runtime.run_id) != current:
        raise ValueError("temporal pretraining invocation changed during source verification")
