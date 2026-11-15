"""Bind owned Linux stage observations to existing TPE transactional recorders.

Private single-target path. Original guardians persist stage receipts. This
does not open submission, infer success, authorize retry, or change Windows.
"""
import copy
import hashlib
import math
import os
import time

from dsnnml.service import linux_tpe_process as process
from dsnnml.service.linux_search_supervision import encoded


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


def _receipt_path(owner):
    from dsnnml.service.tpe_delivery_preparation_supervision import (
        TPEDeliveryPreparationStopRecorder,
    )
    from dsnnml.service.tpe_delivery_recovery_supervision import TPERecoveryExportStopRecorder
    from dsnnml.service.tpe_export_supervision import TPEExportStopRecorder
    from dsnnml.service.tpe_finalization_supervision import TPEFinalizationStopRecorder
    from dsnnml.service.tpe_publication import TPEPublicationStopRecorder
    from dsnnml.service.tpe_retry_preparation_supervision import TPERetryPreparationStopRecorder
    from dsnnml.service.tpe_retry_supervision import TPERetryStopRecorder
    from dsnnml.service.tpe_selection_supervision import TPESelectionStopRecorder
    from dsnnml.service.tpe_supervision import TPERegisteredRootStopRecorder

    names = {TPERegisteredRootStopRecorder: "tpe-supervised-exit.json",
             TPEExportStopRecorder: "tpe-export-supervised-exit.json",
             TPEPublicationStopRecorder: "tpe-publication-supervised-exit.json",
             TPERetryStopRecorder: "tpe-retry-supervised-exit.json",
             TPERecoveryExportStopRecorder: "tpe-recovery-export-exit.json",
             TPESelectionStopRecorder: "tpe-selection-exit.json",
             TPEFinalizationStopRecorder: "tpe-finalization-exit.json"}
    if type(owner) in names:
        return owner.root / names[type(owner)]
    if type(owner) is TPERetryPreparationStopRecorder:
        from dsnnml.service.tpe_retry_preparation_supervision import _paths
        return _paths(owner.root, owner.stage)[2]
    if type(owner) is TPEDeliveryPreparationStopRecorder:
        from dsnnml.service.tpe_delivery_preparation_supervision import _paths
        return _paths(owner.root, owner.stage)[2]
    raise ValueError("Linux TPE supports only audited single-target stage owners")


class _GuardianRecorder:
    """Original armed context, pickled at spawn; never reconstruct from files."""

    def __init__(self, owner):
        self.owner = owner
        self.target = _receipt_path(owner)
        self.binding = copy.deepcopy(owner.binding)
        self.directory = owner.root / ".linux-tpe-stages" / _digest(self.binding)
        self.authorities = None

    def arm(self):
        from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
        self.owner.arm()
        repository = self.owner.repository
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.authorities = capture_delivery_authorities(repository,
                repository.get_run_with_order(self.owner.root.name))
            repository._assert_authority(connection, self.authorities)

    def observe_export_terminal(self, stopped, launch):
        """Original guardian snapshots files after reaping, before sealing stop."""
        from dsnnml.service.pod_process_identity import capture_pod_process
        from dsnnml.service.tpe_export_supervision import TPEExportStopRecorder

        if (type(self.owner) is not TPEExportStopRecorder or stopped["reason"] != "owner_lost"
                or self.binding.get("version") != "tpe-selection-export-supervision-v1"):
            return None
        if (not self.authorities or process._json(self.directory / "binding.json")["guardian"] != capture_pod_process(os.getpid())
                or process._json(self.directory / "launch.json") != launch):
            raise ValueError("export observation requires its original live guardian")
        root = self.owner.root
        value = {"version": "linux-tpe-export-observation-v1", "run_id": root.name,
                 "supervision_binding_sha256": _digest(self.binding)}
        for key, name in (("terminal_sha256", "tpe-delivery/terminal.json"), ("cancellation_sha256", "cancel-request.json")):
            path = root / name
            value[key] = hashlib.sha256(process._read(path, 8 * 1024 * 1024)).hexdigest() if os.path.lexists(path) else None
        validate_export_observation(root, launch, value)
        return value

    def record(self, observed, launch):
        from dsnnml.service.pod_process_identity import capture_pod_process
        from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
        from dsnnml.service.tpe_finalization_supervision import TPEFinalizationStopRecorder
        from dsnnml.service.tpe_order_contract import CONTRACT
        owner, binding, root = self.owner, self.binding, self.owner.root
        directory, repository = self.directory, owner.repository
        captured = process._json(directory / "binding.json")["guardian"]
        if (not self.authorities or captured != capture_pod_process(os.getpid())
                or observed["tree"]["supervisor_pid"] != os.getpid()
                or process._json(directory / "launch.json") != launch):
            raise ValueError("formal receipt requires its original live guardian")

        value = dict(tree=observed["tree"], timed_out=observed["reason"] == "deadline",
            elapsed_seconds=(time.monotonic_ns() - launch["started_ns"]) / 1e9,
            linux=dict(binding_sha256=_digest(binding), launch=launch, stopped_sha256=_digest(observed)))
        validate(value, binding, root)
        # Serialize the stage receipt with current Run and full ancestry. The
        # existing numerical settlement owns the later protected state change.
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = repository.get_run_with_order(root.name)
            completed_finalization = (type(owner) is TPEFinalizationStopRecorder
                                      and current["run"].get("status") == "succeeded")
            # This exact owner's record() revalidates immutable completion and
            # the original baseline before any formal receipt is written.
            if (current["order"] != owner.order
                    or (current["run"].get("status") != "running" and not completed_finalization)
                    or current["run"].get("internal_execution_contract") != CONTRACT):
                raise ValueError("Linux stopped stage lost its running authority")
            authorities = capture_delivery_authorities(repository, current)
            if authorities[:-1] != self.authorities[:-1]:
                raise ValueError("Linux stopped stage ancestors changed since launch")
            repository._assert_authority(connection, authorities)
            if owner.binding != binding:
                raise ValueError("Linux stopped stage owner changed")
            owner.record(value)
            # Completion marker is written only after the formal stage receipt.
            # A crash between the two is unresolved, never repaired from loose JSON.
            from dsnnml.service.linux_search_supervision import write_once
            write_once(directory / "recorded.json", encoded(dict(
                contract="linux-tpe-formal-stop-v1", binding_sha256=_digest(binding),
                receipt_name=self.target.name,
                receipt_sha256=hashlib.sha256(process._read(self.target, 8 * 1024 * 1024)).hexdigest())))

    def accept(self, observed):
        read_formal(self.owner.root, self.binding, self.target.name, observed)
        self.owner.recorded = True


def validate_export_observation(root, launch, value):
    """Recheck the file hashes sealed in the original stop, never mint them."""
    keys = {"version", "run_id", "supervision_binding_sha256", "terminal_sha256", "cancellation_sha256"}
    binding = process._json(root / "tpe-export-supervision-start.json")
    if (type(value) is not dict or set(value) != keys or value["version"] != "linux-tpe-export-observation-v1"
            or value["run_id"] != root.name or binding.get("version") != "tpe-selection-export-supervision-v1"
            or value["supervision_binding_sha256"] != _digest(binding)
            or value["supervision_binding_sha256"] != launch.get("supervision_binding_sha256")):
        raise ValueError("export observation differs from its original stage")
    for key, name in (("terminal_sha256", "tpe-delivery/terminal.json"), ("cancellation_sha256", "cancel-request.json")):
        path = root / name
        actual = hashlib.sha256(process._read(path, 8 * 1024 * 1024)).hexdigest() if os.path.lexists(path) else None
        if value[key] != actual:
            raise ValueError("export terminal or cancellation changed after original stop")


def read_formal(root, binding, name, observed=None):
    """Consume, never fabricate, the original guardian's completed handoff."""
    if not isinstance(name, str) or not name.startswith("tpe-") or name != os.path.basename(name):
        raise ValueError("invalid formal receipt name")
    directory = root / ".linux-tpe-stages" / _digest(binding)
    marker_raw = process._read(directory / "recorded.json", 8192)
    marker = process._json(directory / "recorded.json", 8192)
    raw = process._read(root / name, 8 * 1024 * 1024)
    receipt = process._json(root / name)
    if marker != dict(contract="linux-tpe-formal-stop-v1", binding_sha256=_digest(binding),
                      receipt_name=name, receipt_sha256=hashlib.sha256(raw).hexdigest()):
        raise ValueError("Linux formal receipt completion differs")
    if type(receipt) is not dict or receipt.get("binding") != binding:
        raise ValueError("Linux formal receipt belongs to another stage")
    validate(receipt.get("stopped"), binding, root)
    if observed is not None and receipt["stopped"]["linux"]["stopped_sha256"] != _digest(observed):
        raise ValueError("Linux formal receipt differs from observed stop")
    if (process._read(root / name, 8 * 1024 * 1024) != raw
            or process._read(directory / "recorded.json", 8192) != marker_raw):
        raise ValueError("Linux formal handoff changed during inspection")
    return receipt


def execute(registry, request, owner, seconds, cancellation_token):
    if owner.request != request or request.runtime.local_workspace().absolute() != owner.root:
        raise ValueError("Linux TPE owner differs from request")
    recorder = _GuardianRecorder(owner)
    deadline = time.monotonic() + seconds

    return process.execute(registry, request, directory=recorder.directory, timeout_seconds=seconds,
        remaining_budget=lambda: max(0., deadline - time.monotonic()),
        before_process_start=recorder.arm, on_process_stopped=recorder.accept,
        cancellation_token=cancellation_token, supervision_binding_sha256=_digest(recorder.binding),
        guardian_recorder=recorder)
