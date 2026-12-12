"""Same-grid source observations; no stop, transaction or training permission."""

import hashlib
import re
from pathlib import Path

from dsnnml.domain.temporal_graph import SHAPE
from dsnnml.service.s3_temporal_pod_recovery import (
    CONTRACT,
    _bytes,
    _canonical,
    inspect_stage,
    read_stage_files,
    stage_files_valid,
)

FIELD = "s3_temporal_pod_claim"
TRAINING_FIELD = "s3_temporal_checkpoint_claim"
PRETRAINING_FIELD = "s3_temporal_pretraining_claim"
SAFE_ID = r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}"


def _trained_count(records, phase):
    """Separate recorded phases by identity, not by assuming one failed root."""
    if phase is None:
        return len(records)
    if type(phase) is not dict or type(phase.get("source_job_id")) is not str:
        raise ValueError("temporal failed ancestor identity missing")
    matches = [index for index, record in enumerate(records)
               if record["run"]["job_id"] == phase["source_job_id"]]
    if len(matches) != 1 or matches[0] == 0:
        raise ValueError("temporal mixed lineage requires a trained prefix and retained failed suffix")
    return matches[0]


def registration_phase(records, evidence):
    """Preserve the full transaction chain and every unstarted ancestor."""
    from dsnnml.service.temporal_pretraining_observation import registration_observation

    phase = evidence.get("temporal_pretraining_ancestor")
    if phase is None:
        if any(PRETRAINING_FIELD in record["run"] for record in records):
            raise ValueError("temporal registration lost its unstarted ancestor")
        return None
    if len(records) < 2:
        raise ValueError("temporal mixed registration requires both recorded phases")
    trained = _trained_count(records, phase)
    from dsnnml.service.temporal_import_observation import OBSERVATION_CONTRACTS as IMPORT_CONTRACTS
    from dsnnml.service.temporal_ready_observation import CONTRACT as READY_CONTRACT

    if phase.get("contract") == READY_CONTRACT:
        from dsnnml.service.temporal_ready_observation import (
            registration_observation as register_ready,
        )

        phase = register_ready(records[trained:], phase)
    elif phase.get("contract") in IMPORT_CONTRACTS:
        from dsnnml.service.temporal_import_observation import (
            registration_observation as register_import,
        )

        phase = register_import(records[trained:], phase)
    else:
        phase = registration_observation(records[trained:], {"temporal_pretraining": phase})
    ids = [record["run"]["job_id"] for record in records]
    if len(set(ids)) != len(ids):
        raise ValueError("temporal mixed registration repeats a Run")
    for index, record in enumerate(records):
        run = record["run"]
        parent = ids[index + 1] if index + 1 < len(ids) else None
        if (record["order"] != records[0]["order"] or run.get("order_id") != record["order"]["order_id"]
                or run.get("status") != "failed" or run.get("device") != "cpu"
                or run.get("execution_mode") not in {"thread", "process"}
                or run.get("source_job_id") not in ((None, "") if parent is None else (parent,))
                or run.get("root_job_id") != ids[-1] or type(run.get("attempt")) is not int
                or run["attempt"] != len(ids) - index):
            raise ValueError("temporal mixed registration ancestry differs")
        if index == trained - 1:
            if (FIELD in run or TRAINING_FIELD in run
                    or _canonical(run.get(PRETRAINING_FIELD)) != _canonical(phase)):
                raise ValueError("temporal first trained Run differs from observed failed parent")
        elif index < trained - 1 and PRETRAINING_FIELD in run:
            raise ValueError("temporal registration has conflicting phase claims")
    return phase


def registration_training(records, initial_run, evidence):
    """Bind service-only checkpoint observations without file I/O in the transaction."""
    from dsnnml.service.temporal_checkpoint_validation import CONTRACT as CHECKPOINT_CONTRACT
    from dsnnml.service.temporal_trained_import import EVIDENCE, training_indices, verify_sources

    reports = evidence.get("temporal_training")
    stages = evidence.get("temporal_pod_stages")
    phase = registration_phase(records, evidence)
    imports = evidence.get(EVIDENCE, {})
    indices = training_indices(records, phase, imports)
    keys = {"contract", "recovery_authorized", "run_id", "training_id", "node_id", "execution_fingerprint",
            "manifest_sha256", "checkpoint_sha256", "checkpoint_file", "source_identity", "basis_identity",
            "completed_epoch", "completed_batches", "request_sha256"}
    if type(reports) is not list or len(reports) != len(indices) or not reports:
        raise ValueError("temporal registration requires all checkpoint observations")
    for index, (record, report) in enumerate(zip((records[i] for i in indices), reports)):
        node = next(n for n in record["order"]["recipe_snapshot"]["nodes"] if n["component"] == "LSTMBlackbox")
        if (type(report) is not dict or set(report) != keys or report["contract"] != CHECKPOINT_CONTRACT
                or report["recovery_authorized"] is not False
                or report["run_id"] != record["run"]["job_id"]
                or report["training_id"] != record["order"]["order_id"] or report["node_id"] != node["node_id"]
                or any(type(report[key]) is not str or re.fullmatch(r"[0-9a-f]{64}", report[key]) is None
                       for key in ("execution_fingerprint", "manifest_sha256", "checkpoint_sha256",
                                   "source_identity", "basis_identity", "request_sha256"))
                or type(report["checkpoint_file"]) is not str
                or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,254}", report["checkpoint_file"]) is None
                or any(type(report[key]) is not int or report[key] < 0
                       for key in ("completed_epoch", "completed_batches"))
                or any(report[key] != stages[index]["projection"][key] for key in ("source_identity", "basis_identity"))):
            raise ValueError("temporal registered checkpoint identity invalid")
        parent = reports[index + 1] if index + 1 < len(reports) else None
        if (parent is None and TRAINING_FIELD in record["run"]
                or _canonical(record["run"].get(TRAINING_FIELD)) != _canonical(parent)):
            raise ValueError("temporal registered checkpoint ancestry differs")
    _verify_training_ancestry(records, reports, phase, imports)
    verify_sources(records, stages, reports, phase, imports)
    if _canonical(initial_run.get(TRAINING_FIELD)) != _canonical(reports[0]):
        raise ValueError("temporal pending Run differs from observed direct checkpoint")
    return reports


def registration_stages(records, initial_run, evidence):
    """Validate service observations for an atomic pending Run, not execution."""
    from dsnnml.service.temporal_trained_import import EVIDENCE, training_indices

    stages = evidence.get("temporal_pod_stages")
    phase = registration_phase(records, evidence)
    indices = training_indices(records, phase, evidence.get(EVIDENCE, {}))
    if type(stages) is not list or len(stages) != len(indices) or not stages:
        raise ValueError("temporal registration requires all POD observations")
    for index, (record, stage) in enumerate(zip((records[i] for i in indices), stages)):
        if (type(stage) is not dict or set(stage) != {"contract", "source_job_id", "manifest_sha256", "projection"}
                or stage["contract"] != CONTRACT or stage["source_job_id"] != record["run"]["job_id"]
                or type(stage["manifest_sha256"]) is not str
                or re.fullmatch(r"[0-9a-f]{64}", stage["manifest_sha256"]) is None):
            raise ValueError("temporal registered POD identity invalid")
        projection = stage["projection"]
        if (type(projection) is not dict
                or set(projection) != {"artifact_id", "version", "checksum", "source_identity", "basis_identity"}
                or type(projection["artifact_id"]) is not str or not 1 <= len(projection["artifact_id"]) <= 300
                or type(projection["version"]) is not str or not projection["version"]
                or type(projection["checksum"]) is not str
                or re.fullmatch(r"sha256:[0-9a-f]{64}", projection["checksum"]) is None
                or any(type(projection[key]) is not str or re.fullmatch(r"[0-9a-f]{64}", projection[key]) is None
                       for key in ("source_identity", "basis_identity"))):
            raise ValueError("temporal registered projection identity invalid")
        parent = stages[index + 1] if index + 1 < len(stages) else None
        from dsnnml.service.temporal_import_observation import completed_basis

        basis = completed_basis(phase) if phase is not None else None
        if (parent is None and basis is not None
                and _canonical(projection) != _canonical(basis["projection"])):
            raise ValueError("temporal first trained POD differs from its completed unstarted parent")
        if (parent is None and FIELD in record["run"]
                or _canonical(record["run"].get(FIELD)) != _canonical(parent)
                or _canonical(projection) != _canonical(stages[-1]["projection"])):
            raise ValueError("temporal registered POD ancestry differs")
    if _canonical(initial_run.get(FIELD)) != _canonical(stages[0]):
        raise ValueError("temporal pending Run differs from observed direct POD")
    return stages


def applies(order):
    nodes = order.get("recipe_snapshot", {}).get("nodes", [])
    return ("s3_input_binding" in order and len(nodes) == 3
            and {node.get("component") for node in nodes} == {"PODReducer", "LSTMBlackbox", "PODDecoder"})


def context_for(order, jobs_dir, run_id, *, component="PODReducer", upstream=None, source_claim=None,
                pretraining_claim=None):
    from dsnnml.domain.artifacts import ArtifactBindingSet
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.initialization import execution_config_digest
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.domain.temporal_design import temporal_graph_definitions
    from dsnnml.service.node_runner import (
        NodeExecutionContext,
        NodeExecutionEnvelope,
        NodeRuntimeResources,
    )
    from dsnnml.service.stage_manifest import stage_fingerprint

    if not applies(order) or type(run_id) is not str or re.fullmatch(SAFE_ID, run_id) is None:
        raise ValueError("temporal source observation requires owned order and Run")
    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    if profile.shape.value != SHAPE or any("incremental" in node.parameters for node in graph.nodes):
        raise ValueError("temporal ordinary source observation requires same-grid shape")
    network = next(node for node in graph.nodes if node.component == "LSTMBlackbox")
    if (type(order.get("order_id")) is not str or re.fullmatch(SAFE_ID, order["order_id"]) is None
            or network.parameters.get("epochs", 4) > 256 or network.parameters.get("batch_size", 8) > 1024
            or order.get("requested_delivery_format", "onnx") != "onnx"):
        raise ValueError("temporal source requires bounded ordinary CPU/ONNX execution")
    # Match the existing runner's ordinary same-grid stage identity exactly;
    # these are identity discriminators, not new training parameters.
    execution_parameters = dict(order.get("delivery_options") or {})
    execution_parameters.update(__temporal_artifact_contract__="2.0", __temporal_ordinary_epoch_contract__="1.0",
                                __temporal_ordinary_order__=order["order_id"])
    if any("component_definition" in node.parameters for node in graph.nodes):
        execution_parameters["__temporal_definition_contract__"] = "1.0"
    source_inputs = ArtifactBindingSet.from_raw(graph, order["data_bindings"]).for_node(profile.node_id("PODReducer"))
    if component == "PODReducer" and upstream is None:
        inputs = source_inputs
    elif component in {"LSTMBlackbox", "PODDecoder"} and upstream is not None:
        inputs = {"coefficients": upstream}
    else:
        raise ValueError("temporal source observation requires POD or an explicit completed upstream input")
    fingerprint = stage_fingerprint(profile, component, inputs=inputs,
        execution_parameters=execution_parameters, config_digest=execution_config_digest(profile, order))
    envelope = NodeExecutionEnvelope.from_profile(profile, component, inputs=inputs, execution_fingerprint=fingerprint)
    runtime = NodeRuntimeResources.from_local_workspace(run_id, Path(jobs_dir) / run_id, device="cpu", metadata={
        "s3_strict_resume": True, "temporal_training_id": order["order_id"], "execution_shape": SHAPE,
        **({TRAINING_FIELD: source_claim} if source_claim is not None else {}),
        **({PRETRAINING_FIELD: pretraining_claim} if pretraining_claim is not None else {}),
        "source_artifact": source_inputs["snapshots"].to_dict(),
        "data_parameters": dict(graph.metadata["temporal_data"]), "component_definitions": temporal_graph_definitions(graph)})
    return NodeExecutionContext(component=component, node_id=envelope.node_id, stage_id=envelope.stage_id,
        inputs=inputs, execution_fingerprint=fingerprint, envelope=envelope, runtime=runtime)


def _read_lineage(order, jobs_dir, records, *, numerical, pretraining=None, imports=None):
    from dsnnml.service.temporal_trained_import import training_indices, verify_files

    if not applies(order) or type(records) not in (list, tuple) or not 1 <= len(records) <= 64:
        raise ValueError("temporal source observations missing or excessive")
    ids = []
    for record in records:
        if type(record) is not dict or set(record) != {"run", "order"} or type(record["run"]) is not dict:
            raise ValueError("temporal Run observation invalid")
        run = record["run"]
        run_id = run.get("job_id")
        if (type(run_id) is not str or re.fullmatch(SAFE_ID, run_id) is None or run_id in ids
                or _canonical(record["order"]) != _canonical(order) or run.get("order_id") != order.get("order_id")
                or run.get("status") != "failed" or run.get("device") != "cpu"
                or run.get("execution_mode") not in {"thread", "process"}):
            raise ValueError("temporal source Run/order identity differs")
        ids.append(run_id)
    trained = _trained_count(records, pretraining)
    imports = {} if imports is None else imports
    indices = training_indices(records, pretraining, imports)
    inspected = []
    for index, record in enumerate(records):
        run = record["run"]
        parent = ids[index + 1] if index + 1 < len(ids) else None
        observed_parent = run.get("source_job_id")
        if observed_parent == "":
            observed_parent = None
        if (observed_parent != parent or run.get("root_job_id") != ids[-1]
                or type(run.get("attempt")) is not int or run["attempt"] != len(ids) - index):
            raise ValueError("temporal direct parent/root/attempt differs")
        context = context_for(order, jobs_dir, ids[index])
        if run["job_id"] in imports:
            observed = verify_files(order, jobs_dir, record, imports[run["job_id"]])
            inspected.append((context, observed, None, None))
            continue
        if index >= trained:
            from dsnnml.service.temporal_import_observation import (
                OBSERVATION_CONTRACTS as IMPORT_CONTRACTS,
            )
            from dsnnml.service.temporal_import_observation import verify_import_files
            from dsnnml.service.temporal_pretraining_observation import verify_failed_files
            from dsnnml.service.temporal_ready_observation import CONTRACT as READY_CONTRACT
            from dsnnml.service.temporal_ready_observation import verify_ready_files

            phase = pretraining if index == trained else records[index - 1]["run"].get(PRETRAINING_FIELD)
            if type(phase) is dict and phase.get("contract") == READY_CONTRACT:
                verify_ready_files(order, jobs_dir, records[index:], phase, numerical=numerical)
            elif type(phase) is dict and phase.get("contract") in IMPORT_CONTRACTS:
                verify_import_files(order, jobs_dir, records[index:], phase)
            else:
                verify_failed_files(order, jobs_dir, record, phase, records=records[index:])
            inspected.append((context, phase, None, None))
            continue
        reader = inspect_stage if numerical else read_stage_files
        claim, store, result = reader(context, Path(jobs_dir) / ids[index] / "stages", ids[index])
        inspected.append((context, claim, store, result))
    anchor = inspected[indices[-1]]
    for index, (_, claim, _, result) in enumerate(inspected):
        if result is None:
            continue
        origin = result.restored_manifest.get("cache_origin")
        phase_parent = pretraining is not None and index == trained - 1
        run = records[index]["run"]
        if phase_parent:
            from dsnnml.service.temporal_import_observation import completed_basis

            basis = completed_basis(pretraining)
            if (FIELD in run or TRAINING_FIELD in run
                    or _canonical(run.get(PRETRAINING_FIELD)) != _canonical(pretraining)):
                raise ValueError("temporal first POD differs from admitted unstarted parent")
            if basis is not None:
                if (type(origin) is not dict or origin.get("source_job_id") != basis["source_job_id"]
                        or _canonical(origin.get("temporal_pod_stage")) != _canonical(basis)
                        or _canonical(claim["projection"]) != _canonical(basis["projection"])):
                    raise ValueError("temporal first trained POD lost its completed unstarted origin")
            elif origin is not None:
                raise ValueError("temporal failed-POD phase cannot import a completed basis")
        elif PRETRAINING_FIELD in run:
            raise ValueError("temporal trained ancestry carries an unrelated unstarted source")
        elif index + 1 == len(inspected):
            if origin is not None or FIELD in records[index]["run"]:
                raise ValueError("temporal root cannot carry imported POD observation")
        else:
            parent_index = indices[indices.index(index) + 1]
            parent_claim = inspected[parent_index][1]
            if (type(origin) is not dict or origin.get("source_job_id") != ids[parent_index]
                    or _canonical(origin.get("temporal_pod_stage")) != _canonical(parent_claim)
                    or _canonical(records[index]["run"].get(FIELD)) != _canonical(parent_claim)):
                raise ValueError("temporal direct POD differs from admitted/imported parent")
        if _canonical(claim["projection"]) != _canonical(anchor[1]["projection"]):
            raise ValueError("temporal lineage projection identity changed")
    for index, record in enumerate(records):
        if ids[index] in imports:
            parent_index = next(i for i in indices if i > index)
            if _canonical(record["run"].get(FIELD)) != _canonical(inspected[parent_index][1]):
                raise ValueError("trained import retained POD source differs from nearest trained ancestor")
    return inspected


def _training_contexts(order, jobs_dir, records, inspected):
    return [context_for(order, jobs_dir, record["run"]["job_id"], component="LSTMBlackbox",
                        upstream=result.output_artifacts["coefficients"], source_claim=record["run"].get(TRAINING_FIELD),
                        pretraining_claim=record["run"].get(PRETRAINING_FIELD))
            for record, (_, _, _, result) in zip(records, inspected) if result is not None]


def _verify_training_ancestry(records, training, pretraining=None, imports=None):
    from dsnnml.service.temporal_trained_import import training_indices

    indices = training_indices(records, pretraining, imports)
    if len(training) != len(indices) or not training:
        raise ValueError("temporal training observations do not cover recorded phases")
    for index, report in enumerate(training):
        parent = training[index + 1] if index + 1 < len(training) else None
        run = records[indices[index]]["run"]
        if report["run_id"] != run["job_id"]:
            raise ValueError("temporal training observation order differs")
        if pretraining is not None and parent is None:
            if (TRAINING_FIELD in run or run.get("source_job_id") != pretraining["source_job_id"]
                    or _canonical(run.get(PRETRAINING_FIELD)) != _canonical(pretraining)):
                raise ValueError("temporal first training lost its failed ancestor")
        elif PRETRAINING_FIELD in run:
            raise ValueError("temporal checkpoint ancestry has unrelated pretraining claim")
        if (parent is None and TRAINING_FIELD in run
                or _canonical(run.get(TRAINING_FIELD)) != _canonical(parent)):
            raise ValueError("temporal checkpoint ancestry differs from admitted direct source")
        if parent is not None and (report["completed_epoch"], report["completed_batches"]) < (
                parent["completed_epoch"], parent["completed_batches"]):
            raise ValueError("temporal checkpoint progress moved backwards")


def _inspect_lineage(order, jobs_dir, records, *, include_training=False, pretraining=None, imports=None):
    from dsnnml.service.temporal_trained_import import EVIDENCE, verify_files, verify_sources

    imports = {} if imports is None else imports
    inspected = _read_lineage(order, jobs_dir, records, numerical=True, pretraining=pretraining, imports=imports)
    training_contexts, training = [], []
    if include_training:
        from dsnnml.service.temporal_checkpoint_validation import (
            inspect_worker_body,
            inspection_body,
            verify_worker_report,
        )

        training_contexts = _training_contexts(order, jobs_dir, records, inspected)
        training = [inspect_worker_body(inspection_body(context)) for context in training_contexts]
        _verify_training_ancestry(records, training, pretraining, imports)
        verify_sources(records, [item[1] for item in inspected if item[3] is not None], training, pretraining, imports)
        for context, report in zip(training_contexts, training):
            verify_worker_report(inspection_body(context), report)
    # Fresh byte checks after all numerical work prevent an early ancestor
    # observation from silently becoming stale while later ones are checked.
    for index, (context, claim, store, result) in enumerate(inspected):
        if result is None:
            if records[index]["run"]["job_id"] in imports:
                verify_files(order, jobs_dir, records[index], claim)
                continue
            from dsnnml.service.temporal_import_observation import (
                OBSERVATION_CONTRACTS as IMPORT_CONTRACTS,
            )
            from dsnnml.service.temporal_import_observation import verify_import_files
            from dsnnml.service.temporal_pretraining_observation import verify_failed_files
            from dsnnml.service.temporal_ready_observation import CONTRACT as READY_CONTRACT
            from dsnnml.service.temporal_ready_observation import verify_ready_files

            if claim.get("contract") == READY_CONTRACT:
                verify_ready_files(order, jobs_dir, records[index:], claim)
            elif claim.get("contract") in IMPORT_CONTRACTS:
                verify_import_files(order, jobs_dir, records[index:], claim)
            else:
                verify_failed_files(order, jobs_dir, records[index], claim, records=records[index:])
            continue
        if (hashlib.sha256(_bytes(store._path(context), 1024 * 1024)).hexdigest() != claim["manifest_sha256"]
                or not stage_files_valid(store, result.restored_manifest)):
            raise ValueError("temporal source changed during final lineage check")
    from dsnnml.domain.temporal_geometry import MAX_TEMPORAL_BYTES
    from dsnnml.service.s3_temporal_pod_recovery import read_temporal_artifact

    read_temporal_artifact(inspected[0][0].inputs["snapshots"], MAX_TEMPORAL_BYTES)
    return {"recovery_authorized": False, "pod_stages": [item[1] for item in inspected if item[3] is not None],
            **({EVIDENCE: imports} if imports else {}),
            **({"pretraining_ancestor": pretraining} if pretraining is not None else {}),
            **({"training": training} if include_training else {})}


def prepare_lineage(order, jobs_dir, records, *, include_training=False, _verified_states=None, pretraining=None,
                    _inspector=None, imports=None):
    """Observe a complete lineage; caller must separately prove all stops."""
    if include_training:
        from dsnnml.service.temporal_lineage_validation import observe_lineage

        return observe_lineage(order, jobs_dir, records, verified_states=_verified_states, pretraining=pretraining,
                               _inspector=_inspector, imports=imports)
    return _inspect_lineage(order, jobs_dir, records, pretraining=pretraining, imports=imports)
