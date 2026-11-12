"""Read-only root control request reconstruction from service records.

No reservation, launch, policy load or data access. This observation must be
rechecked at admission; it is not a training permit or a retry policy.
"""

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.initialization import execution_config_digest
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.cnn_control_plan import read_control_plan, validate_control_scope
from dsnnml.service.cnn_execution import _parameters
from dsnnml.service.cnn_search_exit_evidence import _object, _read
from dsnnml.service.node_runner import (
    NodeExecutionContext,
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeRuntimeResources,
)
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.stage_manifest import stage_fingerprint
from dsnnml.training.parameter_control import LearningRateControl

_RUN_KEYS = ("job_id", "order_id", "status", "device", "source_job_id", "root_job_id", "attempt",
             "delivery_options", "internal_execution_contract", "cnn_control_recovery")


def reconstruct_control_attempt(repository, jobs_root, run_id, plan, *, active_request=None):
    return _reconstruct_control_attempt(repository, jobs_root, run_id, plan,
        active_request=active_request, expected_status="running")


def reconstruct_failed_control_attempt(repository, jobs_root, run_id, plan):
    return _reconstruct_control_attempt(repository, jobs_root, run_id, plan,
        active_request=None, expected_status="failed")


def _reconstruct_control_attempt(repository, jobs_root, run_id, plan, *, active_request, expected_status):
    """Rebuild a running attempt with bounded failed ancestry; no launch permit.

    The original root execution fingerprint/control identity stays fixed. Only
    the execution Run and explicitly pinned direct-parent checkpoint change.
    Checkpoint bytes/numerics, settled exits and budgets need separate admission.
    """
    if type(run_id) is not str or not ProductionOrderRepository._valid_id(run_id):
        raise ValueError("invalid control Run identity")
    record = repository.get_run_with_order(run_id)
    if record is None:
        raise ValueError("control Run authority missing")
    if not record["run"].get("source_job_id"):
        return _reconstruct_control_request(repository, jobs_root, run_id, plan,
            active_request=active_request, expected_status=expected_status)
    jobs_root = Path(jobs_root).absolute()

    def observe():
        identifier, lineage, seen, order, origin, attempt = run_id, [], set(), None, None, None
        while True:
            if (type(identifier) is not str or not ProductionOrderRepository._valid_id(identifier)
                    or identifier in seen or len(seen) >= 32):
                raise ValueError("invalid control retry lineage")
            seen.add(identifier)
            current = deepcopy(repository.get_run_with_order(identifier))
            if current is None:
                raise ValueError("control retry ancestor missing")
            run = current["run"]
            if order is None:
                order, origin, attempt = current["order"], run.get("root_job_id"), run.get("attempt")
                if type(attempt) is not int or not 2 <= attempt <= 32:
                    raise ValueError("invalid control retry generation")
            if (run.get("job_id") != identifier or run.get("root_job_id") != origin
                    or current["order"] != order or run.get("order_id") != order.get("order_id")
                    or type(run.get("attempt")) is not int or run["attempt"] != attempt
                    or run.get("status") != (expected_status if identifier == run_id else "failed")
                    or run.get("device") != "cpu" or run.get("internal_execution_contract")
                    or run.get("delivery_options") != order.get("delivery_options", {})):
                raise ValueError("control retry authority differs")
            workspace = jobs_root / identifier
            if workspace.resolve(strict=True) != workspace:
                raise ValueError("control retry workspace redirects")
            disk_order = json.loads(_read(workspace / "order.json", 8 * 1024 * 1024), object_pairs_hook=_object)
            disk_run = json.loads(_read(workspace / "status.json", 8 * 1024 * 1024), object_pairs_hook=_object)
            if disk_order != order or any(disk_run.get(key) != run.get(key) for key in _RUN_KEYS):
                raise ValueError("control retry disk authority differs")
            lineage.append({"run": {key: run.get(key) for key in _RUN_KEYS}, "order": order})
            if identifier == origin:
                if attempt != 1 or run.get("source_job_id"):
                    raise ValueError("control retry root differs")
                return lineage
            identifier, attempt = run.get("source_job_id"), attempt - 1

    initial = observe()
    origin = initial[0]["run"]["root_job_id"]
    source = initial[0]["run"]["source_job_id"]
    original = reconstruct_failed_control_request(repository, jobs_root, origin, plan)
    envelope = original["request"].envelope
    from dsnnml.service.checkpoint_integrity import checkpoint_identity

    stem, identity = checkpoint_identity(envelope.component, envelope.node_id, envelope.execution_fingerprint)
    pointer = jobs_root / source / "checkpoints/in_progress" / (stem + "-resume.json")
    raw = _read(pointer, 65536)
    manifest = json.loads(raw, object_pairs_hook=_object)
    if (type(manifest) is not dict or any(manifest.get(key) != value for key, value in identity.items())
            or type(manifest.get("completed_epoch")) is not int
            or not 1 <= manifest["completed_epoch"] <= read_control_plan(plan)["parameters"]["epochs"]
            or "completed_batches" in manifest):
        raise ValueError("control retry checkpoint pointer differs")
    runtime = NodeRuntimeResources.from_local_workspace(run_id, jobs_root / run_id, device="cpu",
        metadata={"executor": "node_process", "defer_cnn_checkpoint_cleanup": True,
            "resume_source_run_id": source, "control_origin_run_id": origin,
            "control_source_manifest_sha256": hashlib.sha256(raw).hexdigest()})
    request = replace(original["request"], request_id=f"{run_id}:{envelope.stage_id}:{envelope.node_id}", runtime=runtime)
    expected = request.to_json()
    if active_request is not None and active_request.to_json() != expected:
        raise ValueError("active control request differs from retry authority")

    def recheck():
        original["recheck"]()
        if observe() != initial or _read(pointer, 65536) != raw:
            raise ValueError("control retry source changed")
        if request.to_json() != expected or (active_request is not None and active_request.to_json() != expected):
            raise ValueError("control retry request changed")

    recheck()
    return {"request": request, "recheck": recheck, "training_ready": False}


def reconstruct_control_request(repository, jobs_root, run_id, plan, *, active_request=None):
    """Rebuild one running root CNN request; cross-Run recovery stays separate."""
    return _reconstruct_control_request(repository, jobs_root, run_id, plan,
        active_request=active_request, expected_status="running")


def reconstruct_failed_control_request(repository, jobs_root, run_id, plan):
    """Read-only original request of a failed root; never dispatch authority."""
    return _reconstruct_control_request(repository, jobs_root, run_id, plan,
        active_request=None, expected_status="failed")


def _reconstruct_control_request(repository, jobs_root, run_id, plan, *, active_request, expected_status):
    if type(run_id) is not str or not ProductionOrderRepository._valid_id(run_id):
        raise ValueError("invalid control Run identity")
    root = Path(jobs_root).absolute() / run_id
    value = read_control_plan(plan)

    def observe():
        record = deepcopy(repository.get_run_with_order(run_id))
        if not isinstance(record, dict) or not isinstance(record.get("run"), dict) or not isinstance(record.get("order"), dict):
            raise ValueError("control Run authority missing")
        run, order = record["run"], record["order"]
        if (run.get("job_id") != run_id or run.get("root_job_id") != run_id or run.get("source_job_id")
                or type(run.get("attempt")) is not int or run["attempt"] != 1
                or run.get("status") != expected_status or run.get("device") != "cpu"
                or run.get("internal_execution_contract") or not order.get("order_id")
                or run.get("order_id") != order["order_id"]
                or order.get("requested_delivery_format") != "onnx"
                or order.get("initialization_policy", "runtime_policy") not in {"runtime_policy", "fresh"}
                or run.get("delivery_options") != order.get("delivery_options", {})):
            raise ValueError("control authority requires a " + expected_status + " standalone CPU/ONNX root")
        if root.resolve(strict=True) != root:
            raise ValueError("redirected control Run workspace")
        saved_order = json.loads(_read(root / "order.json", 8 * 1024 * 1024), object_pairs_hook=_object)
        saved_run = json.loads(_read(root / "status.json", 8 * 1024 * 1024), object_pairs_hook=_object)
        if saved_order != order or any(saved_run.get(key) != run.get(key) for key in _RUN_KEYS):
            raise ValueError("control disk snapshot differs from Run authority")
        return {"run": {key: run.get(key) for key in _RUN_KEYS}, "order": order}

    initial = observe()
    order = initial["order"]
    if "training_control" in order:
        from dsnnml.service.cnn_control_order import plan_order_control

        declared = plan_order_control(order, device=initial["run"]["device"])
        if declared.plan != plan:
            raise ValueError("control execution plan differs from frozen order")
    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    if len(graph.nodes) != 1 or graph.nodes[0].component != "CNNFieldEncoder":
        raise ValueError("control authority requires standalone CNN")
    node = graph.nodes[0]
    bindings = order.get("data_bindings")
    if not isinstance(bindings, dict) or set(bindings) != {node.node_id + ".training_data"}:
        raise ValueError("control authoritative data bindings differ")
    artifact = ArtifactRef.from_value(bindings[node.node_id + ".training_data"])
    if not artifact.checksum:
        raise ValueError("control authoritative data must be checksum pinned")
    inputs = {"training_data": artifact}
    fingerprint = stage_fingerprint(profile, node.component, node_id=node.node_id, inputs=inputs,
        execution_parameters={**order.get("delivery_options", {}), "__cnn_execution_contract__": "3.0",
                              "__cnn_control_plan__": plan.sha256},
        config_digest=execution_config_digest(profile, order))
    envelope = NodeExecutionEnvelope.from_plan(graph, profile.plan, node.node_id,
        inputs=inputs, execution_fingerprint=fingerprint)
    runtime = NodeRuntimeResources.from_local_workspace(run_id, root, device="cpu",
        metadata={"executor": "node_process", "defer_cnn_checkpoint_cleanup": True})
    context = NodeExecutionContext(node.component, node.node_id, envelope.stage_id,
        inputs=inputs, envelope=envelope, runtime=runtime)
    parameters = _parameters(context)
    validate_control_scope(context, parameters, LearningRateControl(**value["initial"]))
    if parameters != value["parameters"]:
        raise ValueError("control authority recipe differs from plan")
    request = NodeExecutionRequest(f"{run_id}:{envelope.stage_id}:{node.node_id}", envelope, runtime)
    expected = request.to_json()
    if active_request is not None and active_request.to_json() != expected:
        raise ValueError("active control request differs from service authority")

    def recheck():
        if observe() != initial:
            raise ValueError("control Run authority changed")
        if request.to_json() != expected or (active_request is not None and active_request.to_json() != expected):
            raise ValueError("control request changed after reconstruction")

    recheck()
    return {"request": request, "recheck": recheck, "training_ready": False}
