"""Trusted owner hooks for request-bound TPE stopped evidence, not admission.

Use arm/record as Windows NodeProcessExecutor callbacks or through the private
Linux stage-binding adapter. Caller-supplied JSON is not proof of ownership;
only the owning supervisor may invoke record, before existing settlement.
"""

import copy
import hashlib

from dsnnml.service.cnn_search_supervision import validate_tree_observation
from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _publish
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    prepare_multi_tpe_order,
    prepare_seeded_tpe_order,
    prepare_tpe_order,
)


def _binding(request, order, *, seeded=False, multi=False):
    if type(seeded) is not bool or type(multi) is not bool or (seeded and multi):
        raise ValueError("TPE supervision contract modes are exclusive booleans")
    request.validate()
    runtime = request.runtime
    root = runtime.local_workspace().absolute()
    if (root.name != runtime.run_id or root.resolve(strict=True) != root
            or runtime.device != "cpu" or runtime.metadata):
        raise ValueError("TPE supervision requires an owned plain CPU Run request")
    compiler = prepare_multi_tpe_order if multi else prepare_seeded_tpe_order if seeded else prepare_tpe_order
    prepared = compiler(order, root, runtime.run_id)
    expected = prepared["context"].envelope
    if (request.envelope.to_dict() != expected.to_dict()
            or request.request_id != f"{runtime.run_id}:{expected.stage_id}:{expected.node_id}"):
        raise ValueError("TPE supervised request differs from immutable order")
    raw = request.to_json().encode("utf-8")
    version = "tpe-multi-supervision-v1" if multi else "tpe-seeded-supervision-v1" if seeded else "tpe-supervision-v1"
    return root, {"version": version, "run_id": runtime.run_id,
                  "request_id": request.request_id, "request_sha256": hashlib.sha256(raw).hexdigest(),
                  "order_fingerprint": prepared["order_fingerprint"]}


def _validate_stop(value, *, binding=None, root=None):
    if isinstance(value, dict) and "linux" in value:
        from dsnnml.service.linux_tpe_binding import validate
        validate(value, binding, root)
        return
    if (not isinstance(value, dict) or set(value) != {"tree", "timed_out", "elapsed_seconds"}
            or type(value["timed_out"]) is not bool or not _seconds(value["elapsed_seconds"])):
        raise ValueError("invalid TPE supervisor stopped observation")
    tree = value["tree"]
    validate_tree_observation(tree, tree.get("exitcode") if isinstance(tree, dict) else None, allow_success=True)


class TPEStopRecorder:
    """One-shot local hooks; re-opening an intent is deliberately not allowed."""
    _bind = staticmethod(_binding)

    def __init__(self, request, order):
        self.request, self.order = copy.deepcopy((request, order))
        self.root, self.binding = self._bind(self.request, self.order)
        self.armed = False
        self.recorded = False

    def arm(self):
        if self.armed or self.recorded:
            raise ValueError("TPE supervision already armed")
        root, binding = self._bind(self.request, self.order)
        if root != self.root or binding != self.binding or (root / "tpe").exists():
            raise ValueError("TPE supervision must precede the owned attempt")
        if (root / "tpe-supervised-exit.json").exists():
            raise ValueError("TPE supervision has an existing exit observation")
        _publish(root / "tpe-supervision-start.json", self.binding)
        self.armed = True

    def record(self, stopped):
        if not self.armed or self.recorded:
            raise ValueError("TPE stopped observation requires its armed owner")
        stopped = copy.deepcopy(stopped)
        _validate_stop(stopped, binding=self.binding, root=self.root)
        if _decode(_read(self.root / "tpe-supervision-start.json")) != self.binding:
            raise ValueError("TPE supervision intent changed")
        _publish(self.root / "tpe-supervised-exit.json", {
            "binding": self.binding, "stopped": stopped, "recovery_authorized": False})
        self.recorded = True


class TPERegisteredRootStopRecorder(TPEStopRecorder):
    """Serialize a registered root's start against owning lifecycle writes."""

    _contract = CONTRACT

    def __init__(self, repository, request, order):
        from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities

        super().__init__(request, order)
        self.repository = repository
        before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
        self.authorities = capture_delivery_authorities(repository, before, _contract=self._contract)
        run = before["run"]
        if (len(self.authorities) != 1 or before["order"] != self.order or run.get("status") != "running"
                or any(key.startswith("tpe_") for key in run)):
            raise ValueError("root start requires its fresh registered running authority")

    def arm(self):
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.repository._assert_authority(connection, self.authorities)
            self._arm_registered()

    def _arm_registered(self):
        before = self.authorities[0]
        if (_decode(_read(self.root / "order.json")) != before["order"]
                or _decode(_read(self.root / "status.json")) != before["run"]
                or any(path.name.startswith("tpe") for path in self.root.iterdir())):
            raise ValueError("root start replica differs or attempt was already used")
        super().arm()


class SeededTPEStopRecorder(TPEStopRecorder):
    """Internal multi-seed request binding; only the owning supervisor records."""

    @staticmethod
    def _bind(request, order):
        return _binding(request, order, seeded=True)


class MultiTPEStopRecorder(TPEStopRecorder):
    """Internal vector request binding, not admission or recovery authorization."""

    @staticmethod
    def _bind(request, order):
        return _binding(request, order, multi=True)


class MultiTPERegisteredRootStopRecorder(TPERegisteredRootStopRecorder):
    """Vector root start uses the same transactional ownership as scalar roots."""

    _contract = MULTI_CONTRACT
    _bind = staticmethod(MultiTPEStopRecorder._bind)


def inspect_multi_tpe_stopped(request, order):
    """Inspect the vector contract's owned stop; never infer a retry grant."""
    return _inspect_stopped_binding(request, _binding(request, order, multi=True))


def inspect_tpe_stopped(request, order):
    """Read stable supervisor evidence; no live PID lookup or retry permission."""
    return _inspect_stopped_binding(request, _binding(request, order))


def inspect_seeded_tpe_stopped(request, order):
    """Multi-seed stopped receipt only; no repository lifecycle or retry grant."""
    return _inspect_stopped_binding(request, _binding(request, order, seeded=True))


def _inspect_stopped_binding(request, bound):
    root, binding = bound
    start_path, exit_path = root / "tpe-supervision-start.json", root / "tpe-supervised-exit.json"
    start, raw = _read(start_path), _read(exit_path)
    receipt = _decode(raw)
    if (_decode(start) != binding or not isinstance(receipt, dict)
            or set(receipt) != {"binding", "stopped", "recovery_authorized"}
            or receipt["binding"] != binding or receipt["recovery_authorized"] is not False):
        raise ValueError("TPE stopped receipt differs from owned request")
    _validate_stop(receipt["stopped"], binding=binding, root=root)
    if _read(start_path) != start or _read(exit_path) != raw:
        raise ValueError("TPE stopped evidence changed during inspection")
    return {"tree_exit_status": "observed_empty_owned_job", "recovery_authorized": False,
            "run_id": request.runtime.run_id, "request_sha256": binding["request_sha256"],
            "receipt_sha256": hashlib.sha256(raw).hexdigest(),
            "elapsed_seconds_upper_bound": receipt["stopped"]["elapsed_seconds"],
            "exitcode": receipt["stopped"]["tree"]["exitcode"], "timed_out": receipt["stopped"]["timed_out"],
            "pending_checks": ["source_run_authority", "search_journal_and_time_pins",
                               "checkpoint_import_and_budget_reservation", "single_dispatch_recheck"]}


def inspect_stopped_tpe_retry(repository, jobs_root, source_id, child_id, *, cancellation_token=None, _historical=False):
    return _inspect_stopped_training_retry(repository, jobs_root, source_id, child_id,
        cancellation_token=cancellation_token, _historical=_historical, multi=False)


def inspect_stopped_multi_tpe_retry(repository, jobs_root, source_id, child_id, *, cancellation_token=None, _historical=False):
    """Internal vector root stop/authority proof; no candidate restore permission."""
    return _inspect_stopped_training_retry(repository, jobs_root, source_id, child_id,
        cancellation_token=cancellation_token, _historical=_historical, multi=True)


def _inspect_stopped_training_retry(repository, jobs_root, source_id, child_id, *, cancellation_token, _historical, multi):
    """Combine direct authority and stopped evidence; charge supervisor time once.

    Current attempt evidence accepts fresh prior=0 only. This does not invent a
    terminal journal after a hard exit or authorize replay of missing progress.
    """
    from pathlib import Path

    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.tpe_retry_authority import (
        inspect_multi_tpe_retry_authority,
        inspect_tpe_retry_authority,
    )

    def inspect_authority():
        if multi:
            return inspect_multi_tpe_retry_authority(repository, jobs_root, source_id, child_id,
                                                     cancellation_token=cancellation_token, _historical=_historical)
        return inspect_tpe_retry_authority(repository, jobs_root, source_id, child_id,
                                           cancellation_token=cancellation_token, _historical=_historical)

    authority = inspect_authority()
    if authority.get("source_kind") in {"supervised_retry", "supervised_retry_preparation", "supervised_root_interruption"}:
        # The direct source already has a revalidated cumulative supervisor bill;
        # do not replace it with a fresh-attempt time or add its elapsed twice.
        return authority
    source = copy.deepcopy(repository.get_run_with_order(source_id))
    if not isinstance(source, dict) or not isinstance(source.get("order"), dict):
        raise ValueError("TPE stopped source disappeared")
    context = (prepare_multi_tpe_order if multi else prepare_tpe_order)(
        source["order"], Path(jobs_root) / source_id, source_id)["context"]
    request = NodeExecutionRequest(f"{source_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    inspect_stop = inspect_multi_tpe_stopped if multi else inspect_tpe_stopped
    stopped = inspect_stop(request, source["order"])
    upper = stopped["elapsed_seconds_upper_bound"]
    if upper < authority["charged_seconds"]:
        raise ValueError("TPE supervisor elapsed time does not bound its attempt")
    if (repository.get_run_with_order(source_id) != source
            or inspect_authority() != authority
            or inspect_stop(request, source["order"]) != stopped):
        raise ValueError("TPE stopped source changed during inspection")
    # Use the order limit, not observed+remaining when an attempt already exceeded it.
    limit = source["order"]["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"]
    return {**authority, "journal_observed_seconds": authority["charged_seconds"],
            "charged_seconds": upper, "remaining_seconds": max(0., limit - upper),
            "time_budget_exhausted": upper >= limit,
            "stopped_receipt_sha256": stopped["receipt_sha256"], "tree_exit_status": stopped["tree_exit_status"],
            "supervisor_timed_out": stopped["timed_out"], "supervisor_exitcode": stopped["exitcode"],
            "pending_checks": ["checkpoint_import_and_numerical_restore", "retry_budget_reservation_and_single_dispatch"]}
