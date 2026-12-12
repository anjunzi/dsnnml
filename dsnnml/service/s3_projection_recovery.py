"""Strict completed projection import, under the dedicated POD stop protocol.

The approved trajectory pins the exact bundle, not a newly rebuilt projection.
Validate recorded reports for identity/consistency; do not rerun the trajectory.
"""

import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

FIELD = "s3_projection_stage_claim"


def applies(order):
    nodes = order.get("recipe_snapshot", {}).get("nodes", [])
    return "s3_input_binding" in order and len(nodes) == 1 and nodes[0].get("component") == "PODProjection"


def context_for(order):
    from dsnnml.domain.artifacts import ArtifactBindingSet
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.initialization import execution_config_digest
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionEnvelope
    from dsnnml.service.stage_manifest import stage_fingerprint

    if not applies(order):
        raise ValueError("strict projection reuse requires an owned S3 order")
    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    inputs = ArtifactBindingSet.from_raw(graph, order["data_bindings"]).for_node(graph.nodes[0].node_id)
    parameters = {**dict(order.get("delivery_options") or {}),
                  "__pod_projection_reuse_contract__": "1.0", "__pod_projection_order__": order["order_id"]}
    fingerprint = stage_fingerprint(profile, "PODProjection", inputs=inputs,
        execution_parameters=parameters, config_digest=execution_config_digest(profile, order))
    envelope = NodeExecutionEnvelope.from_profile(profile, "PODProjection", inputs=inputs,
                                                  execution_fingerprint=fingerprint)
    return NodeExecutionContext(component="PODProjection", node_id=envelope.node_id, stage_id=envelope.stage_id,
                                inputs=inputs, execution_fingerprint=fingerprint, envelope=envelope)


def _identity(ref):
    return {key: getattr(ref, key) for key in ("artifact_id", "version", "checksum")}


def _bounded_bytes(raw_path, limit):
    path = Path(raw_path)
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("projection JSON exceeds its bounded contract")
    return raw


def _json_file(raw_path, limit):
    value = json.loads(_bounded_bytes(raw_path, limit))
    json.dumps(value, allow_nan=False)
    return value


def _reports(context, result, source_id):
    from dsnnml.service.pod_projection_execution import _contract_npz, _read

    source, basis, trajectory = (context.inputs[name] for name in ("source", "basis", "trajectory"))
    projection = result.output_artifacts["projection"]
    raw = _read(projection, 64 * 1024 * 1024)
    # Bytes are already pinned by the separately approved trajectory digest.
    # Only inspect the original identity, never rebuild or republish the ZIP.
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        if archive.getinfo("manifest.json").file_size > 2 * 1024 * 1024:
            raise ValueError("projection bundle manifest exceeds its contract")
        package = json.loads(archive.read("manifest.json"))
    period = context.parameters["sample_period_seconds"]
    for name, ref in (("source", source), ("basis", basis)):
        expected = {key: value for key, value in ref.metadata.items() if key != "contract_id"}
        if package[name] != {**expected, "version": ref.version}:
            raise ValueError("projection package source identity differs")
    if package["sample_period_seconds"] != period or package["contract"] != "pod-source-projection-v1":
        raise ValueError("projection package contract differs")
    provenance = _json_file(result.artifacts["provenance"], 65536)
    if provenance != {"contract": "pod-projection-build-v1", "source": _identity(source), "basis": _identity(basis),
                      "artifact_sha256": projection.checksum[7:], "sample_period_seconds": period,
                      "training_performed": False}:
        raise ValueError("projection provenance differs")
    report = _json_file(result.artifacts["report"], 2 * 1024 * 1024)
    coordinates = {key: source.metadata[key] for key in ("states", "controls", "outputs")}
    expected = {"contract": "pod-projection-evaluation-v1", "projection": _identity(projection),
                "trajectory": _identity(trajectory), "coordinates": coordinates, "source_version": source.version,
                "basis_version": basis.version, "sample_period_seconds": period}
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("projection evaluation provenance differs")
    arrays = _contract_npz(_read(trajectory, 32 * 1024 * 1024), "pod-projection-trajectory-v1")
    count = len(arrays["controls"])
    metrics = report["metrics"]
    if (type(metrics["interval_count"]) is not int or metrics["interval_count"] != count
            or metrics["projection_identity_sha256"] != package["numeric_identity_sha256"]
            or metrics["evaluation_scope"] != "supplied_trajectory_only"):
        raise ValueError("projection evaluation scope differs")
    per_variable = {}
    for group, error in (("states", "state_error"), ("outputs", "output_error")):
        values = metrics[error]
        for key in ("rmse_per_coordinate", "max_abs_per_coordinate", "relative_l2_per_coordinate"):
            sequence = values[key]
            if not isinstance(sequence, list) or len(sequence) != len(coordinates[group]):
                raise ValueError("projection error coordinate count differs")
            for value in sequence:
                if value is None and key == "relative_l2_per_coordinate":
                    continue
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError("projection error must be finite and nonnegative")
        for index, coordinate in enumerate(coordinates[group]):
            rmse, maximum = values["rmse_per_coordinate"][index], values["max_abs_per_coordinate"][index]
            if rmse > maximum + 1e-12:
                raise ValueError("projection error bounds differ")
            per_variable[group + "/" + coordinate["name"]] = {
                "unit": coordinate["unit"], "rmse": rmse, "max_error": maximum}
    summary = {"trajectory_intervals": count}
    relative = metrics["output_error"]["relative_l2_per_coordinate"]
    if all(value is not None for value in relative):
        summary["max_output_relative_l2"] = max(relative)
    card = _json_file(result.artifacts["card"], 4 * 1024 * 1024)
    if (card.get("architecture") != "PODProjection" or card.get("job_id") != source_id
            or card.get("subject_id") != source_id or card.get("normalization") != {"applied": False}
            or card.get("training") != {"mode": "source_operator_projection", "training_performed": False}
            or card.get("extra", {}).get("provenance") != provenance
            or card.get("evaluation") != {"summary": summary, "per_variable": per_variable,
                "scope": "supplied_trajectory_only", "report": report}
            or result.metrics != summary or result.outputs.get("summary") != {
                **summary, "component": "PODProjection", "bundle": result.artifacts["bundle"],
                "delivery_type": "pod_projection_bundle"}):
        raise ValueError("projection card or stage report differs")


def inspect_stage(context, source_root, source_id):
    from dsnnml.service.pod_projection_reuse import supports, verify_inputs
    from dsnnml.service.stage_manifest import StageManifestStore

    verify_inputs(context)
    root = Path(source_root)
    if not root.is_dir() or root.resolve() != root.absolute() or root.is_symlink():
        raise ValueError("projection stage directory missing or redirected")
    store = StageManifestStore(root)
    path = store._path(context)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("projection completed stage missing or oversized")
    before = _bounded_bytes(path, 4 * 1024 * 1024)
    result, reason = store._restore_from_path(context, path)
    if result is None or not supports(context, result) or set(result.output_artifacts) != {"projection"}:
        raise ValueError("projection completed stage invalid: " + reason)
    manifest = result.restored_manifest
    if (manifest.get("inputs") != store._inputs(context)
            or manifest.get("execution_envelope") != context.envelope.to_dict()
            or manifest.get("execution_runtime", {}).get("run_id") != source_id):
        raise ValueError("projection stage identity differs")
    _reports(context, result, source_id)
    if _bounded_bytes(path, 4 * 1024 * 1024) != before or not store._validate_integrity(manifest)[0]:
        raise ValueError("projection stage changed during inspection")
    return {"contract": "s3-projection-completed-stage-v1", "source_job_id": source_id,
            "manifest_sha256": hashlib.sha256(before).hexdigest(),
            "projection": _identity(result.output_artifacts["projection"]),
            "origin_source_job_id": (manifest.get("cache_origin") or {}).get("source_job_id")}, store, result


def prepare(order, jobs_dir, source_id):
    try:
        return inspect_stage(context_for(order), Path(jobs_dir) / source_id / "stages", source_id)[0]
    except Exception as exc:
        raise ValueError("projection completed source failed strict validation") from exc


def restore_stage(target, context):
    metadata = context.runtime.metadata
    source_id = metadata["s3_projection_source_run_id"]
    sources = target._restore_sources
    if len(sources) != 1 or sources[0][0] != source_id:
        raise ValueError("projection direct source missing")
    claim, source, result = inspect_stage(context, sources[0][1], source_id)
    if claim != metadata.get(FIELD):
        raise ValueError("projection source changed after admission")
    return target._import_lineage_result(context, source_id, source, result,
        validation_reason="s3_projection_direct_stage_verified_no_rebuild")
