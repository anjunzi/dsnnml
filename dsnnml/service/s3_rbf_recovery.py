"""Strict direct RBF complete-stage import; lifecycle authorization is separate.

No cache fallback, fitting or remote I/O. The service must first prove stopped
ancestors and an owned Run transaction before supplying this internal claim.
"""

import hashlib
import re
from pathlib import Path

from dsnnml.service.rbf_artifact_validation import (
    CHECKPOINT_BYTES,
    DATA_BYTES,
    JSON_BYTES,
    MODEL_BYTES,
    _canonical,
    _json,
)

FIELD = "s3_rbf_stage_claim"
SOURCE = "s3_rbf_source_run_id"
LIMITS = {"checkpoint": CHECKPOINT_BYTES, "model": MODEL_BYTES, "report": JSON_BYTES, "base_card": JSON_BYTES}


def applies(order):
    nodes = order.get("recipe_snapshot", {}).get("nodes", [])
    return "s3_input_binding" in order and len(nodes) == 1 and nodes[0].get("component") == "RBFLifter"


def context_for(order):
    from dsnnml.domain.artifacts import ArtifactBindingSet
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.initialization import execution_config_digest
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionEnvelope
    from dsnnml.service.stage_manifest import stage_fingerprint

    if not applies(order):
        raise ValueError("RBF strict reuse requires an owned S3 order")
    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    inputs = ArtifactBindingSet.from_raw(graph, order["data_bindings"]).for_node(graph.nodes[0].node_id)
    fingerprint = stage_fingerprint(profile, "RBFLifter", inputs=inputs,
        execution_parameters=dict(order.get("delivery_options") or {}), config_digest=execution_config_digest(profile, order))
    envelope = NodeExecutionEnvelope.from_profile(profile, "RBFLifter", inputs=inputs, execution_fingerprint=fingerprint)
    return NodeExecutionContext(component="RBFLifter", node_id=envelope.node_id, stage_id=envelope.stage_id,
                                inputs=inputs, execution_fingerprint=fingerprint, envelope=envelope)


def _bytes(path, limit):
    with Path(path).open("rb") as stream:
        raw = stream.read(limit + 1)
    if not 0 < len(raw) <= limit:
        raise ValueError("RBF stage file size invalid")
    return raw


def _reports(context, result, source_id, *, _verification_requests=None):
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.pod_projection_execution import _read
    from dsnnml.service.pod_projection_worker import verify_rbf_isolated

    kinds = {"checkpoint": ("checkpoint", "pt"), "model": ("model", "onnx"),
             "report": ("report", "json"), "base_card": ("report", "json")}
    if set(context.inputs) != {"interpolation_data"} or set(result.artifacts) != set(kinds):
        raise ValueError("RBF completed input/artifact set differs")
    refs = {key: ArtifactRef.from_local_file(key, result.artifacts[key], kind=kind, format=fmt)
            for key, (kind, fmt) in kinds.items()}
    body = dict(source=context.inputs["interpolation_data"].to_dict(),
        artifacts={key: ref.to_dict() for key, ref in refs.items()}, parameters=context.parameters,
        node_id=context.node_id, execution_fingerprint=context.execution_fingerprint, run_id=source_id)
    if _verification_requests is None:
        verify_rbf_isolated(body)
    else:
        # Internal lineage collector only; no claim is returned to its caller
        # until every queued body passes the bounded isolated batch below.
        _verification_requests.append(body)
    report = _json(_read(refs["report"], JSON_BYTES))
    metrics = report["validation"]["metrics"]
    dimensions = {"source_points": report["fit_report"]["source_dim"], "target_points": report["fit_report"]["target_dim"],
                  "coordinate_dimension": report["fit_report"]["coord_dim"]}
    outputs = {"summary": {**metrics, "component": "RBFLifter", "delivery_type": "spatial_reconstruction_operator",
        "onnx_step_model": result.artifacts["model"], **dimensions, "validation_samples": report["validation"]["samples"],
        "stages": [{"stage_id": context.stage_id, "node_id": context.node_id, "component": "RBFLifter",
                    "status": "succeeded", "metrics": metrics}]}}
    if _canonical(result.metrics) != _canonical(metrics) or _canonical(result.outputs) != _canonical(outputs):
        raise ValueError("RBF completed-stage metrics/outputs differ from validated report")
    if set(result.output_artifacts) != {"dense_field"}:
        raise ValueError("RBF completed output port differs")
    ref = result.output_artifacts["dense_field"]
    if (ref.kind != "model" or ref.format != "onnx" or ref.version != "1.0"
            or ref.checksum != refs["model"].checksum or str(ref.local_path()) != result.artifacts["model"]
            or _canonical(ref.metadata) != _canonical({"component": "RBFLifter", "source_dim": dimensions["source_points"],
                                                       "target_dim": dimensions["target_points"]})):
        raise ValueError("RBF completed output reference differs from model")
    return {"artifact_id": ref.artifact_id, "version": ref.version, "checksum": ref.checksum,
            "checkpoint_checksum": refs["checkpoint"].checksum}


def inspect_stage(context, source_root, source_id, *, _verification_requests=None):
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.node_runner import NodeExecutionResult
    from dsnnml.service.stage_manifest import StageManifestStore

    if (context.component != "RBFLifter" or context.envelope is None or not isinstance(source_id, str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", source_id) is None):
        raise ValueError("RBF direct completed stage requires owned node and source")
    root = Path(source_root)
    if (root.name != "stages" or root.parent.name != source_id or not root.is_dir()
            or root.resolve() != root.absolute() or root.is_symlink()):
        raise ValueError("RBF stage directory missing or redirected")
    store = StageManifestStore(root)
    path = store._path(context)
    if not path.is_file() or path.is_symlink():
        raise ValueError("RBF direct completed stage missing")
    before = _bytes(path, 4 * 1024 * 1024)
    manifest = _json(before)
    expected = {"status": "succeeded", "component": "RBFLifter", "stage_id": context.stage_id,
                "node_id": context.node_id, "execution_fingerprint": context.execution_fingerprint,
                "inputs": store._inputs(context), "execution_envelope": context.envelope.to_dict(), "cache_reusable": True}
    runtime = manifest.get("execution_runtime") or {}
    if (any(_canonical(manifest.get(key)) != _canonical(value) for key, value in expected.items())
            or runtime.get("run_id") != source_id or runtime.get("device") != "cpu"
            or set(manifest.get("artifacts", {})) != set(LIMITS)):
        raise ValueError("RBF completed stage execution identity differs")
    for name, limit in LIMITS.items():
        raw = Path(manifest["artifacts"][name])
        owned = store._local_artifact_path(raw)
        if owned is None or raw != owned or raw.is_symlink() or not 0 < owned.stat().st_size <= limit:
            raise ValueError("RBF stage file missing, external, redirected or oversized")
    if not store._validate_integrity(manifest)[0]:
        raise ValueError("RBF completed stage integrity invalid")
    result = NodeExecutionResult(metrics=dict(manifest["metrics"]), artifacts=dict(manifest["artifacts"]),
        output_artifacts={name: ArtifactRef.from_value(ref) for name, ref in manifest["output_artifacts"].items()},
        outputs=dict(manifest["outputs"]))
    result.restored_manifest = manifest
    model = _reports(context, result, source_id, _verification_requests=_verification_requests)
    origin = manifest.get("cache_origin")
    if origin is None:
        if model["artifact_id"] != f"{source_id}:{context.node_id}:dense_field":
            raise ValueError("RBF root output identity differs from source Run")
    else:
        previous = origin.get("rbf_completed_stage")
        if (not isinstance(previous, dict) or previous.get("contract") != "s3-rbf-completed-stage-v1"
                or _canonical(previous.get("model")) != _canonical(model)
                or previous.get("source_job_id") != origin.get("source_job_id")
                or origin.get("type") != "source_job" or origin.get("source_execution_fingerprint") != context.execution_fingerprint):
            raise ValueError("RBF imported model identity lacks matching direct source claim")
    if _bytes(path, 4 * 1024 * 1024) != before or not store._validate_integrity(manifest)[0]:
        raise ValueError("RBF stage changed during inspection")
    return {"contract": "s3-rbf-completed-stage-v1", "source_job_id": source_id, "model": model,
            "manifest_sha256": hashlib.sha256(before).hexdigest(),
            "origin_source_job_id": None if origin is None else origin["source_job_id"]}, store, result


def prepare(order, jobs_dir, source_id):
    try:
        return inspect_stage(context_for(order), Path(jobs_dir) / source_id / "stages", source_id)[0]
    except Exception as exc:
        raise ValueError("RBF completed source failed strict validation") from exc


def validate_claim(claim, source_id):
    """Validate the internal claim's exact shape, never grant authorization."""
    safe_id = r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}"
    if (type(source_id) is not str or re.fullmatch(safe_id, source_id) is None
            or type(claim) is not dict
            or set(claim) != {"contract", "source_job_id", "manifest_sha256", "model", "origin_source_job_id"}
            or claim["contract"] != "s3-rbf-completed-stage-v1" or claim["source_job_id"] != source_id):
        raise ValueError("RBF completed-stage claim identity invalid")
    origin, model = claim["origin_source_job_id"], claim["model"]
    if (origin is not None and (type(origin) is not str or re.fullmatch(safe_id, origin) is None or origin == source_id)
            or type(model) is not dict or set(model) != {"artifact_id", "version", "checksum", "checkpoint_checksum"}
            or type(model["artifact_id"]) is not str or not 1 <= len(model["artifact_id"]) <= 300
            or model["version"] != "1.0"
            or type(claim["manifest_sha256"]) is not str or re.fullmatch("[0-9a-f]{64}", claim["manifest_sha256"]) is None
            or any(type(value) is not str or re.fullmatch("sha256:[0-9a-f]{64}", value) is None
                   for value in (model["checksum"], model["checkpoint_checksum"]))):
        raise ValueError("RBF completed-stage claim model/origin invalid")


def prepare_lineage(order, jobs_dir, records, *, _verified_states=None):
    """Check every direct stage against authoritative Run observations.

    The caller separately proves stops and rechecks these observations inside
    its Run transaction. No filesystem assertion can replace those checks.
    """
    if not applies(order) or type(records) not in (list, tuple) or not 1 <= len(records) <= 64:
        raise ValueError("RBF completed-stage lineage missing or excessive")
    ids = []
    for record in records:
        if type(record) is not dict or set(record) != {"run", "order"} or type(record["run"]) is not dict:
            raise ValueError("RBF lineage observation invalid")
        run = record["run"]
        run_id = run.get("job_id")
        if (type(run_id) is not str or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id) is None
                or run_id in ids or _canonical(record["order"]) != _canonical(order)
                or run.get("order_id") != order.get("order_id") or run.get("status") != "failed"
                or run.get("device") != "cpu" or run.get("execution_mode") != "thread"):
            raise ValueError("RBF lineage order/Run identity invalid")
        ids.append(run_id)
    for index, record in enumerate(records):
        run = record["run"]
        parent = ids[index + 1] if index + 1 < len(ids) else None
        observed_parent = run.get("source_job_id")
        if type(observed_parent) is str and observed_parent == "":
            observed_parent = None  # Existing root Run persistence convention.
        if (run.get("root_job_id") != ids[-1] or type(run.get("attempt")) is not int
                or run["attempt"] != len(ids) - index or observed_parent != parent):
            raise ValueError("RBF lineage direct parent/root/attempt changed")
        if parent is None:
            if FIELD in run:
                raise ValueError("RBF root must not carry an imported-stage claim")
        else:
            validate_claim(run.get(FIELD), parent)
    context = context_for(order)
    requests = []
    inspected = [inspect_stage(context, Path(jobs_dir) / run_id / "stages", run_id,
                               _verification_requests=requests) for run_id in ids]
    claims = [item[0] for item in inspected]
    for index, (claim, _, result) in enumerate(inspected):
        parent = ids[index + 1] if index + 1 < len(ids) else None
        if claim["origin_source_job_id"] != parent or _canonical(claim["model"]) != _canonical(claims[-1]["model"]):
            raise ValueError("RBF lineage model or direct origin changed")
        if parent is not None:
            admitted = records[index]["run"][FIELD]
            imported = result.restored_manifest["cache_origin"]["rbf_completed_stage"]
            if _canonical(admitted) != _canonical(claims[index + 1]) or _canonical(imported) != _canonical(admitted):
                raise ValueError("RBF ancestor differs from admitted/imported direct-stage claim")
    from dsnnml.service.pod_projection_worker import verify_rbf_batch_isolated
    from dsnnml.service.rbf_artifact_validation import verify_worker_report

    verified = {} if _verified_states is None else _verified_states
    missing = [body for body in requests if _canonical(body) not in verified]
    if missing:
        reports = verify_rbf_batch_isolated(missing)
        for body, report in zip(missing, reports):
            verified[_canonical(body)] = report
    for body in requests:
        # Only this admission's exact full-body observation is reusable. This
        # rereads pinned bytes; no global cache, Run/stop grant or skipped stage.
        verify_worker_report(body, verified[_canonical(body)])
    # A later ancestor's numerical verification must not make an earlier
    # observation stale. Final byte rechecks are fresh, not memoized evidence.
    from dsnnml.service.pod_projection_execution import _read

    for claim, store, result in inspected:
        path = store._path(context)
        if (path.is_symlink() or store.root.resolve() != store.root.absolute()
                or hashlib.sha256(_bytes(path, 4 * 1024 * 1024)).hexdigest() != claim["manifest_sha256"]
                or not store._validate_integrity(result.restored_manifest)[0]):
            raise ValueError("RBF lineage changed during final recheck")
    _read(context.inputs["interpolation_data"], DATA_BYTES)
    return {"recovery_authorized": False, "stages": claims}


def rebind_card(artifacts, replacements, run_id, rewrite):
    from dsnnml.service.rbf_execution import _write_json

    path = Path(artifacts["base_card"])
    card = rewrite(_json(_bytes(path, JSON_BYTES)), replacements)
    card["job_id"] = card["subject_id"] = run_id
    _write_json(path, card)


def verify_imported(context, result):
    model = _reports(context, result, context.runtime.run_id)
    if _canonical(model) != _canonical(context.runtime.metadata[FIELD]["model"]):
        raise ValueError("RBF imported model identity differs from direct source")


def restore_stage(target, context):
    from dsnnml.service.pod_projection_execution import _read

    metadata = context.runtime.metadata
    source_id = metadata.get(SOURCE)
    if (not isinstance(source_id, str) or not source_id or not isinstance(metadata.get(FIELD), dict)
            or len(target._restore_sources) != 1 or target._restore_sources[0][0] != source_id):
        raise ValueError("RBF requires one direct completed source and claim")
    claim, source, result = inspect_stage(context, target._restore_sources[0][1], source_id)
    if _canonical(claim) != _canonical(metadata[FIELD]):
        raise ValueError("RBF source changed after admission")

    def unchanged():
        path = source._path(context)
        if (source.root.resolve() != source.root.absolute() or path.is_symlink()
                or hashlib.sha256(_bytes(path, 4 * 1024 * 1024)).hexdigest() != claim["manifest_sha256"]
                or not source._validate_integrity(result.restored_manifest)[0]):
            raise ValueError("RBF source changed while importing")
        _read(context.inputs["interpolation_data"], DATA_BYTES)

    return target._import_lineage_result(context, source_id, source, result,
        validation_reason="s3_rbf_direct_stage_verified_no_refit", precommit_check=unchanged)
