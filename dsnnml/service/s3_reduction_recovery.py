"""Owned complete POD/DMD stages only: no missing-cache fallback or refitting.

This is service-internal authority, not a request flag. The ordinary launch
protocol remains responsible for stopped ancestors and Run registration.
"""

import hashlib
import json
import zipfile
from pathlib import Path

FIELD = "s3_pod_stage_claim"
DMD_FIELD = "s3_dmd_stage_claim"
ROM_FIELD = "s3_rom_stage_claim"


def applies_rom(order):
    nodes = order.get("recipe_snapshot", {}).get("nodes", [])
    return ("s3_input_binding" in order and len(nodes) == 1
            and nodes[0].get("component") in {"KrylovReducer", "BalancedTruncationReducer"})


def applies(order):
    nodes = order.get("recipe_snapshot", {}).get("nodes", [])
    return "s3_input_binding" in order and len(nodes) == 1 and nodes[0].get("component") == "PODReducer"


def applies_dmd(order):
    nodes = order.get("recipe_snapshot", {}).get("nodes", [])
    return "s3_input_binding" in order and len(nodes) == 1 and nodes[0].get("component") == "DMDReducer"


def _context(order):
    from dsnnml.domain.artifacts import ArtifactBindingSet
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.initialization import execution_config_digest
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionEnvelope
    from dsnnml.service.stage_manifest import stage_fingerprint

    if not (applies(order) or applies_dmd(order) or applies_rom(order)):
        raise ValueError("strict reducer reuse requires an owned S3 order")
    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    inputs = ArtifactBindingSet.from_raw(graph, order["data_bindings"]).for_node(graph.nodes[0].node_id)
    component = graph.nodes[0].component
    fingerprint = stage_fingerprint(profile, component, inputs=inputs,
        execution_parameters=dict(order.get("delivery_options") or {}),
        config_digest=execution_config_digest(profile, order))
    envelope = NodeExecutionEnvelope.from_profile(profile, component, inputs=inputs,
                                                  execution_fingerprint=fingerprint)
    return NodeExecutionContext(component=component, node_id=envelope.node_id, stage_id=envelope.stage_id,
                                inputs=inputs, execution_fingerprint=fingerprint, envelope=envelope)


def inspect_stage(context, source_root, source_id):
    from dsnnml.service.stage_manifest import StageManifestStore

    rom = context.component in {"KrylovReducer", "BalancedTruncationReducer"}
    if context.component not in {"PODReducer", "DMDReducer"} and not rom:
        raise ValueError("unsupported strict reducer component")
    root = Path(source_root)
    if not root.is_dir() or root.is_symlink() or root.resolve() != root.absolute():
        raise ValueError("POD source stage directory missing or redirected")
    store = StageManifestStore(root)
    path = store._path(context)
    if not path.is_file() or path.is_symlink():
        raise ValueError("POD completed stage missing")
    before = path.read_bytes()
    result, reason = store._restore_from_path(context, path)
    if result is None:
        raise ValueError("POD completed stage invalid: " + reason)
    manifest = result.restored_manifest
    if (manifest.get("inputs") != store._inputs(context)
            or manifest.get("execution_envelope") != context.envelope.to_dict()
            or manifest.get("execution_runtime", {}).get("run_id") != source_id
            or set(result.artifacts) != ({"bundle", "card", "checkpoint", "report", "matrices"} if rom
                                        else {"bundle", "card", "checkpoint", "report"})
            or result.output_artifacts):
        raise ValueError("POD completed stage identity differs")
    state = result.outputs.get("stage_state", {})
    if state != {"schema_version": "1.0", "component": context.component,
                 "execution_fingerprint": context.execution_fingerprint,
                 "checkpoint_sha256": manifest["artifact_integrity"]["checkpoint"]["sha256"]}:
        raise ValueError("POD completed state identity differs")
    with zipfile.ZipFile(result.artifacts["bundle"]) as archive:
        members = {"rom.pt": "checkpoint", "rom_matrices.npz": "matrices", "report.json": "report"} if rom else {"reducer.pt": "checkpoint", "report.json": "report"}
        if len(archive.infolist()) != len(members) + 1 or set(archive.namelist()) != {"manifest.json", *members}:
            raise ValueError("POD bundle members differ")
        if archive.getinfo("manifest.json").file_size > 65536:
            raise ValueError("POD bundle manifest exceeds its fixed small schema")
        bundle = json.loads(archive.read("manifest.json"))
        if bundle.get("component") != context.component or bundle.get("bundle_type") != ("state_space_rom" if rom else "reduction") or set(bundle.get("files", {})) != set(members):
            raise ValueError("POD bundle manifest differs")
        for name, key in members.items():
            # Inspect sizes before decompressing; archives cannot amplify the
            # already checked standalone artifact length during admission.
            identity = manifest["artifact_integrity"][key]
            if archive.getinfo(name).file_size != identity["size_bytes"]:
                raise ValueError("POD bundle length differs")
            digest = hashlib.sha256(archive.read(name)).hexdigest()
            if digest != identity["sha256"] or bundle["files"][name] != {"sha256": digest}:
                raise ValueError("POD bundle and stage bytes differ")
    report = json.loads(Path(result.artifacts["report"]).read_text("utf-8"))
    if report.get("source_artifact") != context.inputs["lti_system" if rom else "snapshots"].to_dict() or report.get("parameters") != context.parameters:
        raise ValueError("POD fitted report source or recipe differs")
    if rom:
        from dsnnml.service.s3_rom_state_validation import verify_fitted_state

        verify_fitted_state(context, result, report)
    elif context.component == "DMDReducer":
        from dsnnml.service.s3_dmd_state_validation import verify_fitted_state

        verify_fitted_state(context, result, report)
    else:
        _verify_fitted_state(context, result, report)
    family = "rom" if rom else "dmd" if context.component == "DMDReducer" else "pod"
    claim = {"contract": f"s3-{family}-completed-stage-v1", "source_job_id": source_id,
             "manifest_sha256": hashlib.sha256(before).hexdigest()}
    if path.read_bytes() != before:
        raise ValueError("POD stage changed during inspection")
    return claim, store, result


def _verify_fitted_state(context, result, report):
    import torch

    payload = torch.load(result.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    if (not isinstance(payload, dict) or payload.get("schema_version") != "1.0"
            or payload.get("component") != "PODReducer" or payload.get("node_id") != context.node_id
            or payload.get("execution_fingerprint") != context.execution_fingerprint
            or payload.get("parameters") != context.parameters
            or payload.get("columns") != report["columns"] or payload.get("fit_report") != report["fit_report"]):
        raise ValueError("POD fitted checkpoint identity differs")
    config, state, fit = payload["config"], payload["state_dict"], report["fit_report"]
    from dsnnml.domain.reduction_geometry import snapshot_training_rows

    split = report["split"]
    if (any(type(split.get(key)) is not int for key in ("total_snapshots", "train_snapshots", "holdout_snapshots"))
            or split["total_snapshots"] < 3
            or split["train_snapshots"] != snapshot_training_rows(split["total_snapshots"], "PODReducer")
            or split["holdout_snapshots"] != split["total_snapshots"] - split["train_snapshots"]
            or type(fit.get("n_snapshots")) is not int or fit["n_snapshots"] != split["train_snapshots"]):
        raise ValueError("POD fitted partition differs")
    d, r = config["field_dim"], config["n_modes"]
    if (type(d) is not int or type(r) is not int or not 1 <= r <= min(d, fit["n_snapshots"])
            or d != len(report["columns"]) or config["field_variables"] != report["columns"]
            or fit["field_dim"] != d or fit["n_modes"] != r
            or context.parameters.get("n_modes") not in (None, r)
            or set(state) != {"field_mean", "basis", "explained_var"}):
        raise ValueError("POD fitted dimensions differ")
    for name, shape in (("field_mean", (d,)), ("basis", (d, r)), ("explained_var", (r,))):
        value = state[name]
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or tuple(value.shape) != shape or not torch.isfinite(value).all():
            raise ValueError("POD fitted tensor invalid")
    basis, energy = state["basis"], state["explained_var"]
    if (not torch.allclose(basis.T @ basis, torch.eye(r), atol=1e-4, rtol=1e-4)
            or (energy < 0).any() or energy.sum() > 1.0001
            or abs(float(energy.sum()) - fit["energy_captured"]) > 1e-5):
        raise ValueError("POD fitted basis or energy invalid")
    # No recomputed SVD or model fitting: validate recorded semantics and the
    # already fitted buffers, retaining the original report and partial files.
    card = json.loads(Path(result.artifacts["card"]).read_text("utf-8"))
    if card.get("architecture") != "PODReducer" or card.get("training", {}).get("mode") != "offline_fit":
        raise ValueError("POD fitted card differs")
    json.dumps([report, card, result.outputs, result.metrics], allow_nan=False)


def prepare(order, jobs_dir, source_id):
    """Read-only claim for the direct failed source, not a recovery grant."""
    try:
        claim, _, _ = inspect_stage(_context(order), Path(jobs_dir) / source_id / "stages", source_id)
    except Exception as exc:
        # Archive/Torch readers expose heterogeneous exceptions; this is a
        # rejection boundary, never a fallback to another source or fitting.
        raise ValueError("POD completed source failed strict validation") from exc
    return claim


def restore_stage(target, context):
    """Recheck the admitted direct source and import once; never return None."""
    metadata = context.runtime.metadata
    family = "rom" if context.component in {"KrylovReducer", "BalancedTruncationReducer"} else "dmd" if context.component == "DMDReducer" else "pod"
    source_id = metadata[f"s3_{family}_source_run_id"]
    sources = target._restore_sources
    if len(sources) != 1 or sources[0][0] != source_id:
        raise ValueError("POD required direct source unavailable")
    claim, source, result = inspect_stage(context, sources[0][1], source_id)
    if claim != metadata.get(f"s3_{family}_stage_claim"):
        raise ValueError("POD stage changed after retry admission")
    return target._import_lineage_result(context, source_id, source, result,
        validation_reason=f"s3_{family}_direct_stage_verified_no_refit")
