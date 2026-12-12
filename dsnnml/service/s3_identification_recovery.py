"""Direct completed identification stage validation/import, not admission.

The caller must establish dedicated POD stop and Run lineage authority. Unlike
projection, identification weights are not pinned by an input digest: validate
their numerical relation to every frozen source in the bounded CPU worker.
"""

import hashlib
import io
import json
import zipfile
from pathlib import Path

FIELD = "s3_identification_stage_claim"


def applies(order):
    nodes = order.get("recipe_snapshot", {}).get("nodes", [])
    return "s3_input_binding" in order and len(nodes) == 1 and nodes[0].get("component") == "PODIdentification"


def context_for(order):
    from dsnnml.domain.artifacts import ArtifactBindingSet
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.initialization import execution_config_digest
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionEnvelope
    from dsnnml.service.stage_manifest import stage_fingerprint

    if not applies(order):
        raise ValueError("strict identification reuse requires an owned S3 order")
    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    inputs = ArtifactBindingSet.from_raw(graph, order["data_bindings"]).for_node(graph.nodes[0].node_id)
    parameters = {**dict(order.get("delivery_options") or {}),
                  "__pod_identification_contract__": "1.0", "__pod_identification_order__": order["order_id"]}
    fingerprint = stage_fingerprint(profile, "PODIdentification", inputs=inputs,
        execution_parameters=parameters, config_digest=execution_config_digest(profile, order))
    envelope = NodeExecutionEnvelope.from_profile(profile, "PODIdentification", inputs=inputs,
                                                  execution_fingerprint=fingerprint)
    return NodeExecutionContext(component="PODIdentification", node_id=envelope.node_id, stage_id=envelope.stage_id,
                                inputs=inputs, execution_fingerprint=fingerprint, envelope=envelope)


def _bytes(path, limit):
    with Path(path).open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("identification completed stage exceeds size limit")
    return raw


def _json(path, limit):
    value = json.loads(_bytes(path, limit))
    json.dumps(value, allow_nan=False)
    return value


def _same(left, right):
    # JSON booleans must not compare equal to integers in authority/report data.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _reports(context, result, source_id, *, _verified_states=None):
    from dsnnml.domain.pod_identification_ports import identification_ports
    from dsnnml.service.pod_identification_state import verify_state_report
    from dsnnml.service.pod_projection_worker import verify_identification_isolated

    ref = result.output_artifacts["identification"]
    if (ref.kind != "model" or ref.format != "zip" or ref.metadata != {"contract_id": "pod-identified-discrete-v1"}
            or str(ref.local_path()) != result.artifacts["bundle"]):
        raise ValueError("identification output reference differs")
    groups = identification_ports(context.inputs)
    body = {"artifact": ref.to_dict(), "basis": context.inputs["basis"].to_dict(),
        "training": [context.inputs[name].to_dict() for name in groups["training"]],
        "evaluation": [context.inputs[name].to_dict() for name in groups["evaluation"]],
        "sample_period_seconds": context.parameters["sample_period_seconds"]}
    if _verified_states is not None and ref.checksum in _verified_states:
        # Only a caller-owned admission observation may reuse this calculation.
        # Re-read every source and package; never trust metadata/digest alone.
        checked = verify_state_report(body, _verified_states[ref.checksum])
    else:
        checked = verify_identification_isolated(**body)
        if _verified_states is not None:
            _verified_states[ref.checksum] = checked
    raw = _bytes(ref.local_path(), 16 * 1024 * 1024)
    if hashlib.sha256(raw).hexdigest() != checked["artifact_sha256"]:
        raise ValueError("identification bundle changed after numerical validation")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if archive.getinfo("manifest.json").file_size > 2 * 1024 * 1024:
            raise ValueError("identification bundle manifest oversized")
        package = json.loads(archive.read("manifest.json"))
    report = _json(result.artifacts["report"], 2 * 1024 * 1024)
    if not _same(report, {**package["report"], "artifact_sha256": checked["artifact_sha256"]}):
        raise ValueError("identification standalone report differs from validated package")
    evaluations = [item["metrics"] for item in report["evaluation"]]
    relative = [value for item in evaluations for value in item["output_error"]["relative_l2_per_coordinate"]]
    metrics = {"evaluation_trajectory_count": len(evaluations)}
    if all(value is not None for value in relative):
        metrics["max_output_relative_l2"] = max(relative)
    per_variable = {}
    for axis, error in (("states", "state_error"), ("outputs", "output_error")):
        for index, coordinate in enumerate(report["coordinates"][axis]):
            per_variable[axis + "/" + coordinate["name"]] = {"unit": coordinate["unit"],
                "rmse": max(item[error]["rmse_per_coordinate"][index] for item in evaluations),
                "max_error": max(item[error]["max_abs_per_coordinate"][index] for item in evaluations)}
    card = _json(result.artifacts["card"], 4 * 1024 * 1024)
    expected = {"architecture": "PODIdentification", "job_id": source_id, "subject_id": source_id,
        "normalization": {"applied": False},
        "input_variables": [item["name"] for item in report["coordinates"]["controls"]],
        "output_variables": [item["name"] for item in report["coordinates"]["outputs"]],
        "training": {"mode": "discrete_affine_least_squares", "training_performed": True,
                     "optimizer_used": False, "basis_fitted": False, "fit_report": report["fit"]},
        "evaluation": {"summary": metrics, "per_variable": per_variable,
                       "aggregation": "maximum_over_evaluation_trajectories", "report": report},
        "artifacts": {"reduction_bundle": result.artifacts["bundle"], "report": result.artifacts["report"],
                      "onnx_step_model": None}, "physics": {"enabled": False}}
    outputs = {"summary": {**metrics, "component": "PODIdentification", "bundle": result.artifacts["bundle"],
                           "delivery_type": "pod_identification_bundle"},
               "stage_state": {"schema_version": "1.0", "component": "PODIdentification",
                    "execution_fingerprint": context.execution_fingerprint, "artifact_sha256": checked["artifact_sha256"]}}
    if (any(not _same(card.get(key), value) for key, value in expected.items())
            or card.get("extra", {}).get("delivery_type") != "pod_identification_bundle"
            or not _same(result.metrics, metrics) or not _same(result.outputs, outputs)):
        raise ValueError("identification card or completed-stage output differs")
    return checked


def inspect_stage(context, source_root, source_id, *, _verified_states=None):
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.node_runner import NodeExecutionResult
    from dsnnml.service.stage_manifest import StageManifestStore

    if context.component != "PODIdentification":
        raise ValueError("identification stage component differs")
    root = Path(source_root)
    if not root.is_dir() or root.resolve() != root.absolute() or root.is_symlink():
        raise ValueError("identification stage directory missing or redirected")
    store = StageManifestStore(root)
    path = store._path(context)
    if not path.is_file() or path.is_symlink():
        raise ValueError("identification direct completed stage missing")
    before = _bytes(path, 4 * 1024 * 1024)
    manifest = json.loads(before)
    json.dumps(manifest, allow_nan=False)
    expected = {"status": "succeeded", "component": "PODIdentification", "stage_id": context.stage_id,
                "node_id": context.node_id, "execution_fingerprint": context.execution_fingerprint,
                "inputs": store._inputs(context), "execution_envelope": context.envelope.to_dict()}
    if (any(manifest.get(key) != value for key, value in expected.items())
            or manifest.get("execution_runtime", {}).get("run_id") != source_id
            or type(manifest.get("cache_reusable")) is not bool):
        raise ValueError("identification stage execution identity differs")
    # Root identification stages intentionally are NOT generic cache entries.
    # Inspect the explicit complete stage without changing that old policy.
    limits = {"bundle": 16 * 1024 * 1024, "card": 4 * 1024 * 1024, "report": 2 * 1024 * 1024}
    if set(manifest["artifacts"]) != set(limits) or set(manifest["output_artifacts"]) != {"identification"}:
        raise ValueError("identification stage artifact set differs")
    for name, limit in limits.items():
        owned = store._local_artifact_path(manifest["artifacts"][name])
        if owned is None or owned.stat().st_size > limit:
            raise ValueError("identification stage file missing, external or oversized")
    if not store._validate_integrity(manifest)[0]:
        raise ValueError("identification completed stage integrity invalid")
    result = NodeExecutionResult(metrics=dict(manifest["metrics"]), artifacts=dict(manifest["artifacts"]),
        output_artifacts={name: ArtifactRef.from_value(ref) for name, ref in manifest["output_artifacts"].items()},
        outputs=dict(manifest["outputs"]))
    result.restored_manifest = manifest
    checked = _reports(context, result, source_id, _verified_states=_verified_states)
    if _bytes(path, 4 * 1024 * 1024) != before or not store._validate_integrity(manifest)[0]:
        raise ValueError("identification stage changed during inspection")
    return {"contract": "s3-identification-completed-stage-v1", "source_job_id": source_id,
        "manifest_sha256": hashlib.sha256(before).hexdigest(),
        "identification": {key: getattr(result.output_artifacts["identification"], key)
                           for key in ("artifact_id", "version", "checksum")},
        "model_identity_sha256": checked["model_identity_sha256"],
        "origin_source_job_id": (manifest.get("cache_origin") or {}).get("source_job_id")}, store, result


def prepare(order, jobs_dir, source_id, *, _verified_states=None):
    try:
        return inspect_stage(context_for(order), Path(jobs_dir) / source_id / "stages", source_id,
                             _verified_states=_verified_states)[0]
    except Exception as exc:
        raise ValueError("identification completed source failed strict validation") from exc


def restore_stage(target, context):
    metadata = context.runtime.metadata
    source_id = metadata.get("s3_identification_source_run_id")
    if not isinstance(source_id, str) or not source_id or not isinstance(metadata.get(FIELD), dict):
        raise ValueError("identification direct source and stage claim are required")
    if len(target._restore_sources) != 1 or target._restore_sources[0][0] != source_id:
        raise ValueError("identification direct source missing")
    claim, source, result = inspect_stage(context, target._restore_sources[0][1], source_id)
    if claim != metadata.get(FIELD):
        raise ValueError("identification source changed after admission")

    def unchanged():
        from dsnnml.service.pod_identification_contracts import reader_spec
        from dsnnml.service.pod_projection_execution import _read

        path = source._path(context)
        if (source.root.resolve() != source.root.absolute() or path.is_symlink()
                or hashlib.sha256(_bytes(path, 4 * 1024 * 1024)).hexdigest() != claim["manifest_sha256"]
                or not source._validate_integrity(result.restored_manifest)[0]):
            raise ValueError("identification source changed while importing")
        for name, ref in context.inputs.items():
            contract = "pod-identification-basis-v1" if name == "basis" else "pod-identification-trajectory-v1"
            _read(ref, reader_spec(contract)["byte_limit"])

    return target._import_lineage_result(context, source_id, source, result,
        validation_reason="s3_identification_direct_stage_verified_no_refit", precommit_check=unchanged)
