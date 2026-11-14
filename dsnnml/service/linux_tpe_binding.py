"""Bind owned Linux stage observations to existing TPE transactional recorders.

Private single-target path. Does not open submission, infer success, authorize
retry, reconcile an abandoned owner, or change the existing Windows contract.
"""
import copy
import hashlib
import math
import time

from dsnnml.service.linux_search_supervision import encoded
from dsnnml.service import linux_tpe_process as process


def _digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def validate(value, binding, root):
    """Re-read all raw owned evidence before any historical settlement uses it."""
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.pod_process_identity import _local_scope
    if (type(value) is not dict or set(value) != {"tree", "timed_out", "elapsed_seconds", "linux"}
            or type(binding) is not dict or root is None
            or type(value["linux"]) is not dict
            or set(value["linux"]) != {"binding_sha256", "launch", "stopped_sha256"}):
        raise ValueError("Linux TPE stop requires its stage binding")
    proof = value["linux"]
    expected = _digest(binding)
    if proof["binding_sha256"] != expected:
        raise ValueError("Linux TPE stop belongs to another stage")
    directory = root / ".linux-tpe-stages" / expected
    launch = proof["launch"]
    if (type(launch) is not dict or launch.get("supervision_binding_sha256") != expected
            or launch.get("request_sha256") != binding.get("request_sha256")
            or type(launch.get("started_ns")) is not int or type(launch.get("deadline_ns")) is not int
            or launch["started_ns"] <= 0 or launch["deadline_ns"] <= launch["started_ns"]):
        raise ValueError("Linux TPE launch does not bind request and stage")
    local_scope = _local_scope()
    if (local_scope.get("platform") != "linux"
            or launch.get("owner", {}).get("identity", {}).get("scope") != local_scope):
        raise ValueError("Linux TPE stopped scope differs from current boot or namespace")
    request = NodeExecutionRequest.from_json(process._read(directory / "request.json", 8 * 1024 * 1024).decode("utf-8"))
    if (request.runtime.run_id != binding.get("run_id") or request.runtime.local_workspace().absolute() != root
            or request.request_id != binding.get("request_id")):
        raise ValueError("Linux TPE stop belongs to another Run")
    tree = value["tree"]
    if type(tree) is not dict or type(tree.get("supervisor_pid")) is not int:
        raise ValueError("Linux TPE tree identity missing")
    stopped = process.inspect_stopped(directory, request, launch, tree["supervisor_pid"])
    elapsed = value["elapsed_seconds"]
    if (tree != stopped["tree"] or proof["stopped_sha256"] != _digest(stopped)
            or type(value["timed_out"]) is not bool or value["timed_out"] != (stopped["reason"] == "deadline")
            or type(elapsed) not in (int, float) or not math.isfinite(elapsed)
            or elapsed < (stopped["stopped_ns"] - launch["started_ns"]) / 1e9):
        raise ValueError("Linux TPE stop or elapsed budget changed")
    if _local_scope() != local_scope:
        raise ValueError("Linux TPE local scope changed during inspection")


def execute(registry, request, owner, seconds, cancellation_token):
    from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
    from dsnnml.service.tpe_order_contract import CONTRACT
    from dsnnml.service.tpe_supervision import TPERegisteredRootStopRecorder
    from dsnnml.service.tpe_export_supervision import TPEExportStopRecorder
    from dsnnml.service.tpe_publication import TPEPublicationStopRecorder
    from dsnnml.service.tpe_retry_supervision import TPERetryStopRecorder
    from dsnnml.service.tpe_retry_preparation_supervision import TPERetryPreparationStopRecorder
    from dsnnml.service.tpe_delivery_preparation_supervision import TPEDeliveryPreparationStopRecorder
    from dsnnml.service.tpe_delivery_recovery_supervision import TPERecoveryExportStopRecorder

    allowed = (TPERegisteredRootStopRecorder, TPEExportStopRecorder, TPEPublicationStopRecorder,
               TPERetryStopRecorder, TPERetryPreparationStopRecorder,
               TPEDeliveryPreparationStopRecorder, TPERecoveryExportStopRecorder)
    if type(owner) not in allowed:
        raise ValueError("Linux TPE supports only audited single-target stage owners")
    binding = copy.deepcopy(owner.binding)
    root = request.runtime.local_workspace().absolute()
    repository = owner.repository
    if owner.request != request or root != owner.root:
        raise ValueError("Linux TPE owner differs from request")
    directory = root / ".linux-tpe-stages" / _digest(binding)
    deadline = time.monotonic() + seconds

    def record(observed):
        launch = process._json(directory / "launch.json")
        value = dict(tree=observed["tree"], timed_out=observed["reason"] == "deadline",
            elapsed_seconds=(time.monotonic_ns() - launch["started_ns"]) / 1e9,
            linux=dict(binding_sha256=_digest(binding), launch=launch, stopped_sha256=_digest(observed)))
        validate(value, binding, root)
        # Serialize the stage receipt with current Run and full ancestry. The
        # existing numerical settlement owns the later protected state change.
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = repository.get_run_with_order(request.runtime.run_id)
            if (current["order"] != owner.order or current["run"].get("status") != "running"
                    or current["run"].get("internal_execution_contract") != CONTRACT):
                raise ValueError("Linux stopped stage lost its running authority")
            authorities = capture_delivery_authorities(repository, current)
            repository._assert_authority(connection, authorities)
            if owner.binding != binding:
                raise ValueError("Linux stopped stage owner changed")
            owner.record(value)

    return process.execute(registry, request, directory=directory, timeout_seconds=seconds,
        remaining_budget=lambda: max(0., deadline - time.monotonic()),
        before_process_start=owner.arm, on_process_stopped=record,
        cancellation_token=cancellation_token, supervision_binding_sha256=_digest(binding))
