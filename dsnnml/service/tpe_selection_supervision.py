"""Original Linux selection supervision and interrupted cost, never a retry permit.

Linux scalar controllers use this stage; unresolved stops remain fenced.
Public admission is separate. Never reconstruct an owner from saved files.
"""
import copy
import hashlib
import os
import sys

from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _publish
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from dsnnml.service.tpe_delivery_reservation import FIELD, _delivery_source
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import CONTRACT
from dsnnml.service.tpe_supervision import _binding, _validate_stop

BILL = "tpe_selection_settlement"
DIRECTORY = "tpe-selection-failure-completion"


def _selection_worker(context):
    from dsnnml.service.node_runner import NodeExecutionResult
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_cnn_execution import _Deadline
    from dsnnml.service.tpe_delivery_reservation import reserve_tpe_delivery

    root = context.runtime.local_workspace().absolute()
    repository = ProductionOrderRepository(root.parent)
    before = repository.get_run_with_order(root.name)
    request = _request_for(root, before["order"])
    baseline = _decode(_read(_paths(root)[0]))
    _, binding = _selection_binding(request, before["order"], baseline)
    if (context.envelope.to_dict() != request.envelope.to_dict()
            or _capture(repository, request, before["order"]) != baseline
            or _read(_paths(root)[1]) != _bytes(binding) or not callable(context.remaining_budget)):
        raise ValueError("selection worker differs from its original armed authority")
    token = _Deadline(context.remaining_budget(), context.cancellation_token)
    selected = reserve_tpe_delivery(repository, root.parent, root.name, cancellation_token=token)
    return NodeExecutionResult(outputs=selected)


def execute_owned_selection(repository, request, order, *, cancellation_token=None):
    """Select once, settle original stop, and bind the effective export budget."""
    from dsnnml.service.tpe_root_dispatch import _execute

    owner = TPESelectionStopRecorder(repository, request, order)
    try:
        returned = _execute(request, _selection_worker, owner,
                            owner.baseline["source"]["remaining_seconds"], cancellation_token)
        settle_completed_selection(repository, request, order)
        selected = repository.get_run(owner.root.name)[FIELD]
        if returned.outputs != selected:
            raise ValueError("selection response differs from committed selection")
        budget, _ = prepare_selection_export_budget(repository, request, order)
        return selected, budget
    except Exception as error:
        if owner.recorded and BILL not in repository.get_run(owner.root.name):
            try:
                settle_interrupted_selection(repository, request, order)
            except Exception as settlement_error:
                error.tpe_settlement_error = settlement_error
        raise


def _paths(root):
    return tuple(root / name for name in (
        "tpe-selection-baseline.json", "tpe-selection-start.json", "tpe-selection-exit.json"))


def _selection_binding(request, order, baseline):
    if not sys.platform.startswith("linux"):
        raise ValueError("selection supervision is private Linux scalar CPU only")
    root, binding = _binding(request, order)
    if (type(baseline) is not dict or set(baseline) != {"version", "run_id", "authorities", "source"}
            or baseline["version"] != "tpe-selection-baseline-v1" or baseline["run_id"] != root.name
            or type(baseline["authorities"]) is not list or not baseline["authorities"]
            or type(baseline["source"]) is not dict):
        raise ValueError("selection supervision lacks its original baseline")
    return root, {**binding, "version": "tpe-selection-supervision-v1",
                  "baseline_sha256": hashlib.sha256(_bytes(baseline)).hexdigest()}


def _capture(repository, request, order):
    root, _ = _binding(request, order)
    before = repository.get_run_with_order(root.name)
    if (not sys.platform.startswith("linux") or type(before) is not dict or before["order"] != order
            or before["run"].get("status") != "running" or before["run"].get("device") != "cpu"
            or before["run"].get("internal_execution_contract") != CONTRACT
            or any(key in before["run"] for key in (FIELD, "tpe_delivery_recovery", "tpe_export_settlement",
                   "tpe_publication", "tpe_publication_settlement", "tpe_selection_settlement", "tpe_completion"))):
        raise ValueError("selection supervision requires unclaimed completed training")
    authorities = capture_delivery_authorities(repository, before)
    _, source = _delivery_source(repository, root.parent, root.name, None)
    if (source.get("phase") != "trials_completed" or not _seconds(source.get("remaining_seconds"))
            or source["remaining_seconds"] <= 0):
        raise ValueError("selection supervision lacks completed training budget")
    check_delivery_authorities(repository, authorities)
    return {"version": "tpe-selection-baseline-v1", "run_id": root.name,
            "authorities": list(authorities), "source": source}


class TPESelectionStopRecorder:
    """Fresh owner callbacks only; files cannot mint stopped authority."""

    def __init__(self, repository, request, order):
        self.repository = repository
        self.request, self.order = copy.deepcopy((request, order))
        self.baseline = _capture(repository, self.request, self.order)
        self.root, self.binding = _selection_binding(self.request, self.order, self.baseline)
        self.armed = self.recorded = False

    def arm(self):
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if (self.armed or self.recorded or any(os.path.lexists(path) for path in _paths(self.root))
                    or _capture(self.repository, self.request, self.order) != self.baseline
                    or _selection_binding(self.request, self.order, self.baseline) != (self.root, self.binding)):
                raise ValueError("selection supervision cannot reuse or change its start")
            self.repository._assert_authority(connection, self.baseline["authorities"])
            _publish(_paths(self.root)[0], self.baseline)
            _publish(_paths(self.root)[1], self.binding)
            self.armed = True

    def record(self, stopped):
        if not self.armed or self.recorded:
            raise ValueError("selection stop requires its original armed owner")
        stopped = copy.deepcopy(stopped)
        if type(stopped) is not dict or "linux" not in stopped:
            raise ValueError("selection stop requires original Linux supervision")
        _validate_stop(stopped, binding=self.binding, root=self.root)
        if (_read(_paths(self.root)[0]) != _bytes(self.baseline)
                or _read(_paths(self.root)[1]) != _bytes(self.binding)):
            raise ValueError("selection start baseline changed")
        receipt = {"binding": self.binding, "stopped": stopped, "recovery_authorized": False}
        current = self.repository.get_run_with_order(self.root.name)
        failed = current["run"].get(FIELD)
        if isinstance(failed, dict) and failed.get("phase") == "verification_failed":
            expected = self.baseline["authorities"][-1]
            if current != {"order": expected["order"], "run": {**expected["run"], FIELD: failed}}:
                raise ValueError("failed selection changed its original authority")
            _returned_failed_selection(self.root, self.binding, stopped, failed)
            receipt["worker_selection"] = copy.deepcopy(failed)
        else:
            stage = self.root / ".linux-tpe-stages" / stopped["linux"]["binding_sha256"]
            reason = _decode(_read(stage / "stopped.json"))["reason"]
            if (reason == "owner_cancel" or reason == "completed" and stopped["tree"]["exitcode"] == 0
                    and isinstance(failed, dict) and failed.get("phase") == "verifying"):
                expected = self.baseline["authorities"][-1]
                claim = {"version": "tpe-delivery-reservation-v1", "phase": "verifying",
                         "run_id": self.root.name, "delivery_authorized": False}
                if current != {"order": expected["order"], "run": {**expected["run"], FIELD: claim}}:
                    raise ValueError("canceled selection changed its original uncommitted claim")
                receipt["cancellation_request"], _ = _selection_cancellation(
                    self.root, self.order, expected["run"], self.binding, stopped)
        _publish(_paths(self.root)[2], receipt)
        self.recorded = True


def _selection_cancellation(root, order, source, binding, stopped):
    """Bind original canceled response or forced stop, never late cancel intent."""
    from dsnnml.service.tpe_cancellation import _binding as cancel_binding
    from dsnnml.service.tpe_cancellation import _load

    stage = root / ".linux-tpe-stages" / stopped["linux"]["binding_sha256"]
    raw = _read(stage / "stopped.json")
    original = _decode(raw)
    path, cancellation_binding = cancel_binding(root.parent, {"order": order, "run": source})
    value = _load(root / "cancel-request.json", cancellation_binding)
    response_sha = original["response_sha256"]
    if response_sha is None:
        if (original["reason"] != "owner_cancel" or stopped["tree"]["exitcode"] == 0 or stopped["timed_out"]
                or os.path.lexists(stage / "response.json")):
            raise ValueError("selection cancellation requires an original unreturned owner stop")
    else:
        request_raw, response_raw = [_read(stage / name) for name in ("request.json", "response.json")]
        response = _decode(response_raw)
        completed = original["reason"] == "completed" and stopped["tree"]["exitcode"] == 0
        forced_after_response = original["reason"] == "owner_cancel" and stopped["tree"]["exitcode"] != 0
        # A canceled response does not itself prove exit. The original owner
        # may have had to stop outstanding worker activity after it was written.
        if (not (completed or forced_after_response) or stopped["timed_out"]
                or hashlib.sha256(request_raw).hexdigest() != binding["request_sha256"]
                or hashlib.sha256(response_raw).hexdigest() != response_sha
                or type(response) is not dict or set(response) != {"schema_version", "request_id", "status", "reason", "safe_point"}
                or response["schema_version"] != "1.0" or response["request_id"] != binding["request_id"]
                or response["status"] != "canceled" or response["reason"] != value["reason"]
                or type(response["safe_point"]) is not str or not response["safe_point"] or len(response["safe_point"]) > 200
                or _read(stage / "request.json") != request_raw or _read(stage / "response.json") != response_raw):
            raise ValueError("selection canceled response differs from its original request and stop")
    if (path != root or _read(root / "cancel-request.json") != _bytes(value)
            or _read(stage / "stopped.json") != raw):
        raise ValueError("selection cancellation differs from its original request")
    return value, response_sha


def _returned_failed_selection(root, binding, stopped, claim):
    """Original failed response and finite worker record, not an execution permit."""
    from dsnnml.service.node_runner import NodeExecutionRequest

    keys = {"version", "phase", "run_id", "delivery_authorized", "verification_elapsed_seconds", "error_type"}
    if (type(claim) is not dict or set(claim) != keys
            or claim["version"] != "tpe-delivery-reservation-v1" or claim["phase"] != "verification_failed"
            or claim["run_id"] != root.name or claim["delivery_authorized"] is not False
            or not _seconds(claim["verification_elapsed_seconds"])
            or type(claim["error_type"]) is not str or not claim["error_type"].isidentifier()
            or len(claim["error_type"]) > 200 or claim["error_type"] == "CancellationRequested"):
        raise ValueError("returned selection failure has invalid worker accounting")
    stage = root / ".linux-tpe-stages" / stopped["linux"]["binding_sha256"]
    paths = [stage / name for name in ("request.json", "stopped.json", "response.json")]
    raw = [_read(path) for path in paths]
    request = NodeExecutionRequest.from_json(raw[0].decode("utf-8"))
    original_stop, response = [_decode(value) for value in raw[1:]]
    envelope = request.envelope
    prefix = (f"NodeExecutionError: node execution failed [stage={envelope.stage_id}, "
              f"node={envelope.node_id}, component={envelope.component}]: {claim['error_type']}: ")
    if (hashlib.sha256(raw[0]).hexdigest() != binding["request_sha256"]
            or original_stop["reason"] != "completed" or stopped["tree"]["exitcode"] != 0 or stopped["timed_out"]
            or stopped["elapsed_seconds"] < claim["verification_elapsed_seconds"]
            or hashlib.sha256(raw[2]).hexdigest() != original_stop["response_sha256"]
            or type(response) is not dict or set(response) != {"schema_version", "request_id", "status", "error"}
            or response["schema_version"] != "1.0" or response["request_id"] != binding["request_id"]
            or response["status"] != "failed" or type(response["error"]) is not str
            or not response["error"].startswith(prefix) or [_read(path) for path in paths] != raw):
        raise ValueError("returned selection failure differs from its original response")
    return hashlib.sha256(raw[2]).hexdigest()


def inspect_selection_stopped(repository, request, order):
    """Read exact original guardian evidence, without settling or authorizing."""
    details = _inspect_stopped(repository, request, order)
    if BILL in details[1]["run"]:
        saved = details[1]["run"][BILL]
        reader = _completed_bill if isinstance(saved, dict) and saved.get("phase") == "selected" else _interrupted_bill
        reader(repository, *details)
    return details[-1]


def _inspect_stopped(repository, request, order, *, closed=False, export_history=False, preexport_closed=False):
    from dsnnml.service.linux_tpe_binding import read_formal

    root, _ = _binding(request, order)
    paths = _paths(root)
    raw = [_read(path) for path in paths]
    baseline, start, receipt = [_decode(value) for value in raw]
    _, binding = _selection_binding(request, order, baseline)
    if (start != binding or raw[0] != _bytes(baseline) or raw[1] != _bytes(binding)
            or type(receipt) is not dict or set(receipt) not in (
                {"binding", "stopped", "recovery_authorized"},
                {"binding", "stopped", "recovery_authorized", "worker_selection"},
                {"binding", "stopped", "recovery_authorized", "cancellation_request"})
            or receipt["binding"] != binding or receipt["recovery_authorized"] is not False):
        raise ValueError("selection stop differs from its original start")
    formal = read_formal(root, binding, paths[2].name)
    if formal != receipt:
        raise ValueError("selection formal receipt changed")
    if "worker_selection" in receipt:
        _returned_failed_selection(root, binding, receipt["stopped"], receipt["worker_selection"])
    if "cancellation_request" in receipt:
        cancellation, _ = _selection_cancellation(root, order, baseline["authorities"][-1]["run"], binding, receipt["stopped"])
        if _bytes(cancellation) != _bytes(receipt["cancellation_request"]):
            raise ValueError("selection stop lost its original cancellation request")
    before = repository.get_run_with_order(root.name)
    authorities = capture_delivery_authorities(repository, before)
    if (any(type(flag) is not bool for flag in (closed, export_history, preexport_closed))
            or sum((closed, export_history, preexport_closed)) > 1
            or not export_history and before["run"].get("status") != (
                "canceled" if preexport_closed or closed and "cancellation_request" in receipt
                else "failed" if closed else "running")):
        raise ValueError("selection inspection requires its exact lifecycle")
    entry = (inspect_selection_preexport_closure(root, before, authorities) if preexport_closed else
             _closed_entry(root, before, authorities) if closed else None)
    original = baseline["authorities"]
    running = (_export_history_run(repository, request, order) if export_history else
               entry["before_run"] if closed or preexport_closed else before["run"])
    later = ("tpe_export_settlement", "tpe_publication", "tpe_publication_settlement") if export_history else ()
    current_run = {key: value for key, value in running.items() if key not in (FIELD, BILL, *later)}
    if (list(authorities[:-1]) != original[:-1] or before["order"] != order
            or original[-1] != {"order": order, "run": current_run}
            or current_run.get("status") != "running"):
        raise ValueError("selection source or ancestor authority changed")
    historical = closed or export_history or preexport_closed
    _, source = _delivery_source(repository, root.parent, root.name, None, _historical=historical)
    if source != baseline["source"]:
        raise ValueError("selection completed training evidence changed")
    stopped = receipt["stopped"]
    check_delivery_authorities(repository, authorities)
    if ([_read(path) for path in paths] != raw or read_formal(root, binding, paths[2].name) != formal
            or _delivery_source(repository, root.parent, root.name, None, _historical=historical)[1] != source
            or (export_history and _export_history_run(repository, request, order) != running)
            or (preexport_closed and inspect_selection_preexport_closure(root, before, authorities) != entry)
            or (closed and _closed_entry(root, before, authorities) != entry)):
        raise ValueError("selection stopped evidence changed during inspection")
    report = {"version": "tpe-selection-stop-evidence-v1", "run_id": root.name,
            "baseline_sha256": binding["baseline_sha256"], "receipt_sha256": hashlib.sha256(raw[2]).hexdigest(),
            "source_sha256": hashlib.sha256(_bytes(source)).hexdigest(),
            "elapsed_seconds_upper_bound": stopped["elapsed_seconds"],
            "exitcode": stopped["tree"]["exitcode"], "timed_out": stopped["timed_out"],
            "settlement_performed": False, "recovery_authorized": False,
            "pending_checks": ["selection_terminal_and_budget_settlement", "failure_closure", "retry_admission"]}
    return root, before, baseline, binding, report


def _interrupted_bill(repository, root, before, baseline, binding, stopped):
    """Prove original owner loss, deadline, returned failure or cancellation."""
    from dsnnml.service.linux_tpe_binding import _digest
    from dsnnml.service.linux_tpe_reconcile import _training_handoff
    from dsnnml.service.tpe_cancellation import DurableTPECancellation
    from dsnnml.service.tpe_stage_cancellation import require_export_unstarted

    run, source = before["run"], baseline["source"]
    receipt = _decode(_read(_paths(root)[2]))
    returned = "worker_selection" in receipt
    canceled = "cancellation_request" in receipt
    deadline = stopped["timed_out"] and not returned and not canceled
    claim = {"version": "tpe-delivery-reservation-v1", "phase": "verifying",
             "run_id": root.name, "delivery_authorized": False}
    if (run.get(FIELD) != (receipt["worker_selection"] if returned else claim)
            or (not returned and not canceled and stopped["exitcode"] == 0)
            or DurableTPECancellation(repository, root.parent, root.name).is_requested != canceled):
        raise ValueError("selection interruption requires its exact claim and cancellation authority")
    # The exact verifying claim above is not an export reservation. Reuse only
    # the existing no-later-delivery guard, not its completed-selection rule.
    require_export_unstarted(root, {key: value for key, value in run.items() if key != FIELD})
    names = (("tpe-supervised-exit.json",) if run["attempt"] == 1 else
             ("tpe-retry-verification-exit.json", "tpe-retry-preparation-exit.json", "tpe-retry-supervised-exit.json"))
    response_sha = None
    if canceled or deadline:
        from dsnnml.service.pod_process_identity import observe_pod_process

        previous = _decode(_read(root / names[-1]))["binding"]
        prefix = _training_handoff(root, previous, names=names, _sealed=True,
                                   _owner_stopped=False, _following=(binding,))
        stage = root / ".linux-tpe-stages" / _digest(binding)
        captured, original_stop = [_decode(_read(stage / name)) for name in ("binding.json", "stopped.json")]
        launch = receipt["stopped"]["linux"]["launch"]
        guardian = captured["guardian"]
        if (launch["owner"] != prefix[-1][0]["stopped"]["linux"]["launch"]["owner"]
                or launch["started_ns"] < prefix[-1][2]["stopped_ns"]
                or observe_pod_process(guardian["identity"], expected_sha256=guardian["sha256"])["status"] != "stopped"):
            raise ValueError("selection interruption lacks an ordered original stopped stage")
        if canceled:
            cancellation, response_sha = _selection_cancellation(
                root, before["order"], baseline["authorities"][-1]["run"], binding, receipt["stopped"])
            if _bytes(cancellation) != _bytes(receipt["cancellation_request"]):
                raise ValueError("selection cancellation differs from its sealed request")
        elif (original_stop["reason"] != "deadline" or original_stop["stopped_ns"] < launch["deadline_ns"]
              or stopped["elapsed_seconds_upper_bound"] < source["remaining_seconds"]):
            # A live owner may settle its guardian's actual deadline, but an
            # early/unknown stop cannot become an exhausted-budget receipt.
            raise ValueError("selection deadline lacks its original exhausted budget")
        prefix.append((receipt, captured, original_stop))
    else:
        prefix = _training_handoff(root, binding, names=(*names, "tpe-selection-exit.json"),
                                   _sealed=returned, _owner_stopped=not returned)
    response_sha = (_returned_failed_selection(root, binding, receipt["stopped"], receipt["worker_selection"])
                    if returned else response_sha)
    if (prefix[-1][2]["response_sha256"] != response_sha
            or response_sha is None and os.path.lexists(root / ".linux-tpe-stages" / _digest(binding) / "response.json")):
        raise ValueError("selection interruption cannot replace a returned response")
    upper = stopped["elapsed_seconds_upper_bound"]
    charged = source["charged_seconds"] + upper
    if not _seconds(charged):
        raise ValueError("selection cumulative cost is not finite")
    report = {"version": "tpe-selection-settlement-v1", "run_id": root.name,
              "phase": "canceled" if canceled else "failed" if returned else "interrupted", "source_identity": source["identity"],
              "source_sha256": stopped["source_sha256"], "baseline_sha256": stopped["baseline_sha256"],
              "stopped_receipt_sha256": stopped["receipt_sha256"],
              "stage_prefix_sha256": hashlib.sha256(_bytes(prefix)).hexdigest(),
              "supervised_elapsed_seconds": upper, "charged_seconds": charged,
              "remaining_seconds": max(0., source["remaining_seconds"] - upper),
              "reserved_epochs": source["reserved_epochs"],
              "time_budget_exhausted": upper >= source["remaining_seconds"],
              "exitcode": stopped["exitcode"], "timed_out": stopped["timed_out"],
              "settlement_performed": BILL in run, "recovery_authorized": False}
    if returned:
        report.update(response_sha256=response_sha,
                      worker_selection_sha256=hashlib.sha256(_bytes(receipt["worker_selection"])).hexdigest())
    if canceled:
        report["cancellation_request_sha256"] = hashlib.sha256(_bytes(receipt["cancellation_request"])).hexdigest()
        if response_sha is not None:
            report["response_sha256"] = response_sha
    if BILL in run and run[BILL] != report:
        raise ValueError("selection settlement differs from original stopped accounting")
    return report


def inspect_interrupted_selection(repository, request, order, *, _closed=False):
    """Reprove stopped selection cost and any persisted bill, without writing."""
    details = _inspect_stopped(repository, request, order, closed=_closed)
    report = _interrupted_bill(repository, *details)
    if _inspect_stopped(repository, request, order, closed=_closed) != details or _interrupted_bill(repository, *details) != report:
        raise ValueError("selection accounting evidence changed during inspection")
    return report


def settle_interrupted_selection(repository, request, order, *, _precommit_check=None):
    """Commit original interrupted selection cost once; no failure closure or retry."""
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    authorities = capture_delivery_authorities(repository, before)
    original = inspect_interrupted_selection(repository, request, order)
    saved = {**original, "settlement_performed": True}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        if _precommit_check is not None:
            _precommit_check()
        if inspect_interrupted_selection(repository, request, order) != original:
            raise ValueError("selection accounting changed before settlement")
        if BILL in before["run"]:
            return saved, True
        repository._upsert_run(connection, {**before["run"], BILL: saved})
        # Independent readers still see the old committed Run until this
        # transaction commits. Reprove source files, stages and all ancestors.
        if inspect_interrupted_selection(repository, request, order) != original:
            raise ValueError("selection accounting changed before commit")
    return saved, False


def _completed_bill(repository, root, before, baseline, binding, stopped, *, export_history=False):
    """Account a returned selected result, not an interruption or export permit."""
    from dsnnml.service.linux_tpe_binding import _digest
    from dsnnml.service.linux_tpe_reconcile import _training_handoff
    from dsnnml.service.node_runner import NodeExecutionResult
    from dsnnml.service.tpe_stage_cancellation import (
        inspect_original_selection,
        require_export_unstarted,
    )

    run, source = before["run"], baseline["source"]
    if not export_history:
        require_export_unstarted(root, run)
    if stopped["exitcode"] != 0 or stopped["timed_out"]:
        raise ValueError("completed selection requires its normal stopped worker")
    names = (("tpe-supervised-exit.json",) if run["attempt"] == 1 else
             ("tpe-retry-verification-exit.json", "tpe-retry-preparation-exit.json", "tpe-retry-supervised-exit.json"))
    path = root / ".linux-tpe-stages" / _digest(binding) / "response.json"
    raw = _read(path)
    response = _decode(raw)
    response_sha = hashlib.sha256(raw).hexdigest()
    if (type(response) is not dict or set(response) != {"schema_version", "request_id", "status", "result"}
            or response["schema_version"] != "1.0" or response["request_id"] != binding["request_id"]
            or response["status"] != "succeeded"):
        raise ValueError("completed selection differs from its original successful response")
    selected = NodeExecutionResult.from_transport_dict(response["result"]).outputs
    inspect_original_selection(repository, root, selected, None)
    if export_history:
        from dsnnml.service.tpe_export_supervision import load_export_reservation

        if load_export_reservation(repository, request=_request_for(root, before["order"]), order=before["order"]) != selected:
            raise ValueError("export history differs from original selection response")
    elif selected != run.get(FIELD):
        raise ValueError("completed selection lacks its committed numerical result")
    following = _following_stages(root, before["order"], selected) if export_history else ()
    if not export_history and os.path.lexists(root / "tpe-selection-export-budget.json"):
        # linux_tpe_process creates its exclusive empty directory before the
        # owner's arm callback. Accept only this exact budget-bound empty path;
        # a request, launch, unexpected directory or export intent still fails.
        from dsnnml.service.tpe_export_supervision import _export_binding

        _, export = _export_binding(_request_for(root, before["order"]), before["order"], selected)
        directory = root / ".linux-tpe-stages" / _digest(export)
        if os.path.lexists(directory):
            if directory.resolve(strict=True) != directory or not directory.is_dir() or any(directory.iterdir()):
                raise ValueError("selection prelaunch export directory is not exactly empty")
            following = (export,)
    prefix = _training_handoff(root, binding, names=(*names, "tpe-selection-exit.json"),
                               _sealed=True, _owner_stopped=False, _following=following)
    if prefix[-1][2]["response_sha256"] != response_sha:
        raise ValueError("completed selection response differs from original stop")
    upper = stopped["elapsed_seconds_upper_bound"]
    charged = source["charged_seconds"] + upper
    if (not _seconds(charged) or upper < selected["verification_elapsed_seconds"]
            or selected["source"] != source or _read(path) != raw):
        raise ValueError("completed selection cost or source changed")
    report = {"version": "tpe-selection-settlement-v1", "run_id": root.name, "phase": "selected",
              "source_identity": source["identity"], "source_sha256": stopped["source_sha256"],
              "baseline_sha256": stopped["baseline_sha256"], "stopped_receipt_sha256": stopped["receipt_sha256"],
              "stage_prefix_sha256": hashlib.sha256(_bytes(prefix)).hexdigest(),
              "response_sha256": response_sha, "reservation_sha256": hashlib.sha256(_bytes(selected)).hexdigest(),
              "supervised_elapsed_seconds": upper, "charged_seconds": charged,
              "remaining_seconds": max(0., source["remaining_seconds"] - upper),
              "reserved_epochs": source["reserved_epochs"], "time_budget_exhausted": upper >= source["remaining_seconds"],
              "exitcode": stopped["exitcode"], "timed_out": stopped["timed_out"],
              "settlement_performed": BILL in run, "recovery_authorized": False}
    if BILL in run and run[BILL] != report:
        raise ValueError("completed selection bill differs from original supervised evidence")
    return report


def inspect_completed_selection(repository, request, order, *, _closed_preexport=False):
    """Reprove the normal return and full elapsed cost; do not authorize delivery."""
    details = _inspect_stopped(repository, request, order, preexport_closed=_closed_preexport)
    report = _completed_bill(repository, *details)
    if (_inspect_stopped(repository, request, order, preexport_closed=_closed_preexport) != details
            or _completed_bill(repository, *details) != report):
        raise ValueError("completed selection changed during inspection")
    return report


def settle_completed_selection(repository, request, order, *, _precommit_check=None):
    """Settle returned work once even after late cancellation; never launch export."""
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    authorities = capture_delivery_authorities(repository, before)
    original = inspect_completed_selection(repository, request, order)
    saved = {**original, "settlement_performed": True}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        if _precommit_check is not None:
            _precommit_check()
        if inspect_completed_selection(repository, request, order) != original:
            raise ValueError("completed selection changed before settlement")
        if BILL in before["run"]:
            return saved, True
        repository._upsert_run(connection, {**before["run"], BILL: saved})
        if inspect_completed_selection(repository, request, order) != original:
            raise ValueError("completed selection changed before commit")
    return saved, False


def inspect_selection_export_budget(repository, request, order, *, _closed_preexport=False):
    """Derive the effective budget from a proved settled selection, never a permit.

    Keep the worker's original reservation/response immutable. The subsequent
    export contract must bind this separate snapshot instead of adding both
    bills or silently falling back to worker-only verification cost.
    """
    before = repository.get_run_with_order(request.runtime.run_id)
    saved = before.get("run", {}).get(BILL) if isinstance(before, dict) else None
    if (not isinstance(saved, dict) or saved.get("phase") != "selected"
            or saved.get("settlement_performed") is not True):
        raise ValueError("selection export budget requires its settled normal selection")
    authorities = capture_delivery_authorities(repository, before)
    report = inspect_completed_selection(repository, request, order, _closed_preexport=_closed_preexport)
    if (report != saved or report["remaining_seconds"] <= 0 or report["time_budget_exhausted"]):
        raise ValueError("selection export budget is changed or exhausted")
    original = authorities
    if _closed_preexport:
        root, _ = _binding(request, order)
        entry = inspect_selection_preexport_closure(root, before, authorities)
        original = (*authorities[:-1], {"order": order, "run": entry["before_run"]})
    check_delivery_authorities(repository, authorities)
    return {"version": "tpe-selection-export-budget-v1", "run_id": request.runtime.run_id,
            "source_identity": report["source_identity"],
            "authority_sha256": hashlib.sha256(_bytes(original)).hexdigest(),
            "selection_bill_sha256": hashlib.sha256(_bytes(saved)).hexdigest(),
            "reservation_sha256": report["reservation_sha256"], "response_sha256": report["response_sha256"],
            "baseline_sha256": report["baseline_sha256"], "stopped_receipt_sha256": report["stopped_receipt_sha256"],
            "charged_seconds": report["charged_seconds"], "remaining_seconds": report["remaining_seconds"],
            "reserved_epochs": report["reserved_epochs"], "export_authorized": False}


def load_selection_export_budget(repository, request, order):
    """Read a bound budget only after full source revalidation; never repair it."""
    root, _ = _binding(request, order)
    path = root / "tpe-selection-export-budget.json"
    raw = _read(path)
    if os.path.lexists(root / "tpe-export-supervision-start.json"):
        expected = _historical_export_budget(repository, request, order)
    else:
        before = repository.get_run_with_order(root.name)
        canceled = isinstance(before, dict) and before.get("run", {}).get("status") == "canceled"
        expected = inspect_selection_export_budget(repository, request, order, _closed_preexport=canceled)
    if raw != _bytes(expected) or _read(path) != raw:
        raise ValueError("selection export budget differs from current original evidence")
    return expected


def _request_for(root, order):
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.tpe_order_contract import prepare_tpe_order

    context = prepare_tpe_order(order, root, root.name)["context"]
    return NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)


def _export_history_run(repository, request, order):
    """Bind the actual delivery lifecycle without approving its later cost."""
    from dsnnml.service.tpe_completion import (
        inspect_completion_binding,
        inspect_selected_finalization_binding,
    )
    from dsnnml.service.tpe_export_supervision import load_export_reservation

    root, _ = _binding(request, order)
    before = repository.get_run_with_order(root.name)
    run = before["run"]
    if before["order"] != order or run.get("status") not in {"running", "succeeded", "failed", "canceled"}:
        raise ValueError("selection export history lacks its qualified lifecycle")
    if run["status"] == "succeeded":
        run = inspect_completion_binding(repository, root.parent, root.name)["before_run"]
    elif run["status"] in {"failed", "canceled"}:
        authorities = capture_delivery_authorities(repository, before)
        if "tpe_finalization" in run or os.path.lexists(root / "tpe-finalization-failure-completion"):
            entry = inspect_selected_finalization_binding(root, before, authorities)
            run = entry["before_run"]["tpe_finalization"]["before_run"]
        else:
            run = inspect_selection_delivery_closure(root, before, authorities)["before_run"]
        check_delivery_authorities(repository, authorities)
    load_export_reservation(repository, request, order)  # Structural actual-state binding, not cost approval.
    return run


def inspect_selection_preexport_closure(root, record, authorities):
    """Bind the canceled pre-export decision; numerical proof belongs to caller."""
    from dsnnml.service.tpe_failure_completion import _digest
    from dsnnml.service.tpe_stage_cancellation import (
        _closed_cancellation_binding,
        require_export_unstarted,
    )

    run = record["run"]
    bill = run.get(BILL)
    directory = root / "tpe-preexport-cancellation-completion"
    if (root.resolve(strict=True) != root or directory.resolve(strict=True) != directory
            or run.get("status") != "canceled" or run.get("internal_execution_contract") != CONTRACT
            or not authorities or authorities[-1] != record or type(bill) is not dict
            or bill.get("phase") != "selected" or bill.get("settlement_performed") is not True):
        raise ValueError("selected preexport closure lacks its exact canceled authority")
    require_export_unstarted(root, run)
    raw = _read(directory / "entry.json")
    entry = _decode(raw)
    report = {"version": "tpe-preexport-cancellation-evidence-v1", "run_id": root.name,
              "phase": "canceled", "stage": "before_export", "previous_phase": "selected",
              "next_stage_started": False, "bill_sha256": _digest(bill),
              **{key: bill[key] for key in ("charged_seconds", "remaining_seconds", "reserved_epochs")},
              "closure_authorized": False, "recovery_authorized": False, "writes_performed": False}
    _closed_cancellation_binding(root, record, authorities, report, "preexport")
    if (type(entry["status_before_sha256"]) is not str or len(entry["status_before_sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in entry["status_before_sha256"])
            or _read(root / "status.json") != _bytes(run) or _read(directory / "entry.json") != raw):
        raise ValueError("selected preexport cancellation replica or decision changed")
    return entry


def inspect_selection_publication_gap_closure(root, record, authorities, *, stage):
    """Bind cancellation before publication or after it but before Run success.

    This recognizes the original stage decision only; callers must still prove
    export contents, selection history, original stops and cumulative charges.
    """
    from dsnnml.service.tpe_failure_completion import _digest
    from dsnnml.service.tpe_stage_cancellation import (
        _closed_cancellation_binding,
        require_publication_unstarted,
        require_published_before_completion,
    )

    if stage not in {"prepublication", "postpublication"}:
        raise ValueError("selected publication gap requires its explicit original stage")
    after = stage == "postpublication"
    phase = "published" if after else "exported"
    run = record["run"]
    selection = run.get(BILL)
    bill = run.get("tpe_publication_settlement" if after else "tpe_export_settlement")
    directory = root / ("tpe-" + stage + "-cancellation-completion")
    if (root.resolve(strict=True) != root or directory.resolve(strict=True) != directory
            or run.get("status") != "canceled" or run.get("internal_execution_contract") != CONTRACT
            or not authorities or authorities[-1] != record
            or type(selection) is not dict or selection.get("phase") != "selected"
            or selection.get("settlement_performed") is not True
            or type(bill) is not dict or bill.get("phase") != phase
            or bill.get("settlement_performed") is not True
            or any(key in run for key in ("tpe_delivery_recovery", "tpe_recovery_export_settlement", "tpe_finalization", "tpe_completion"))):
        raise ValueError("selected publication gap lacks its exact canceled authority")
    (require_published_before_completion if after else require_publication_unstarted)(root, run)
    raw = _read(directory / "entry.json")
    entry = _decode(raw)
    report = {"version": "tpe-" + stage + "-cancellation-evidence-v1", "run_id": root.name,
              "phase": "canceled", "stage": "after_publication" if after else "before_publication", "previous_phase": phase,
              "next_stage_started": False, "bill_sha256": _digest(bill),
              **{key: bill[key] for key in ("charged_seconds", "remaining_seconds", "reserved_epochs")},
              "closure_authorized": False, "recovery_authorized": False, "writes_performed": False}
    _closed_cancellation_binding(root, record, authorities, report, stage)
    if (type(entry["status_before_sha256"]) is not str or len(entry["status_before_sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in entry["status_before_sha256"])
            or _read(root / "status.json") != _bytes(run) or _read(directory / "entry.json") != raw):
        raise ValueError("selected publication gap cancellation replica or decision changed")
    return entry


def inspect_selection_delivery_closure(root, record, authorities, *, _pending_replica=False):
    """Bind selected delivery failure/cancellation; stop and cost need reproof.

    This structural reader breaks the history/closure recursion, not the proof
    chain. It never authorizes recovery or substitutes an earlier selection bill.
    """
    from datetime import datetime

    from dsnnml.service.tpe_failure_completion import _digest, _final

    run, order = record["run"], record["order"]
    if os.path.lexists(root / "tpe-postexport-failure-completion"):
        from dsnnml.service.linux_tpe_postexport import inspect_postexport_closure

        # Structural historical binding can read the exact DB-committed
        # snapshot while its pinned old status replica awaits repair. This
        # never replaces downstream full cost/artifact validation or repairs it.
        return inspect_postexport_closure(root, record, authorities, _pending_replica=True)
    if "tpe_finalization" in run or os.path.lexists(root / "tpe-finalization-failure-completion"):
        from dsnnml.service.tpe_completion import inspect_selected_finalization_binding

        return inspect_selected_finalization_binding(root, record, authorities)
    if (run.get("status") == "canceled" and isinstance(run.get(FIELD), dict)
            and run[FIELD].get("phase") == "reserved"):
        return inspect_selection_preexport_closure(root, record, authorities)
    if (run.get("status") == "canceled" and isinstance(run.get(FIELD), dict)
            and run[FIELD].get("phase") == "exported"
            and not any(key in run for key in ("tpe_publication", "tpe_publication_settlement"))):
        return inspect_selection_publication_gap_closure(root, record, authorities, stage="prepublication")
    if (run.get("status") == "canceled" and isinstance(run.get("tpe_publication"), dict)
            and run["tpe_publication"].get("phase") == "published"):
        return inspect_selection_publication_gap_closure(root, record, authorities, stage="postpublication")
    outcome = run.get("status")
    if outcome not in {"failed", "canceled"}:
        raise ValueError("selected delivery closure requires failed or canceled lifecycle")
    category = "cancellation" if outcome == "canceled" else "failure"
    directory = root / ("tpe-delivery-" + category + "-completion")
    paths = (directory / "entry.json", directory / "run.json", root / "status.json")
    raw = [_read(path) for path in paths]
    entry = _decode(raw[0])
    entry_keys = {"version", "run_id", "before_run", "evidence", "order_sha256",
                  "status_before_sha256", "finished_at", "error"}
    if outcome == "canceled":
        entry_keys.add("terminal_status")
    stage = "publication" if any(key in run for key in ("tpe_publication", "tpe_publication_settlement")) else "export"
    field = "tpe_" + stage + "_settlement"
    bill = run.get(field)
    selection = run.get(BILL)
    interrupted_export = (outcome == "failed" and stage == "export" and type(bill) is dict
                          and bill.get("phase") == "interrupted" and type(run.get(FIELD)) is dict
                          and run[FIELD].get("phase") == "executing")
    returned_export = (stage == "export" and type(bill) is dict and bill.get("phase") == outcome
                       and type(run.get(FIELD)) is dict and run[FIELD].get("phase") == outcome)
    uncommitted_export = (stage == "export" and type(bill) is dict and bill.get("phase") == "commit_uncertain"
                          and bill.get("terminal_phase") in ({"exported", "failed"} if outcome == "failed" else {"canceled"})
                          and type(run.get(FIELD)) is dict and run[FIELD].get("phase") == "executing")
    if (root.resolve(strict=True) != root or directory.resolve(strict=True) != directory
            or run.get("internal_execution_contract") != CONTRACT
            or not authorities or authorities[-1] != record
            or any(key in run for key in ("tpe_delivery_recovery", "tpe_recovery_export_settlement", "tpe_finalization", "tpe_completion"))
            or type(selection) is not dict or selection.get("phase") != "selected"
            or selection.get("settlement_performed") is not True
            or type(bill) is not dict or (bill.get("phase") != outcome and not (interrupted_export or uncommitted_export))
            or bill.get("settlement_performed") is not True
            or type(entry) is not dict or set(entry) != entry_keys or entry.get("terminal_status", "failed") != outcome
            or entry["version"] != "tpe-failure-completion-v1" or entry["run_id"] != root.name
            or type(entry["before_run"]) is not dict or entry["before_run"].get("status") != "running"
            or type(entry["finished_at"]) is not str or type(entry["error"]) is not str or not entry["error"].strip()
            or _final(entry) != run or raw[0] != _bytes(entry) or raw[1] != _bytes(run)
            or type(_pending_replica) is not bool
            or (raw[2] != raw[1] and not (_pending_replica and (interrupted_export or returned_export or uncommitted_export)
                and hashlib.sha256(raw[2]).hexdigest() == entry["status_before_sha256"]))
            or entry["order_sha256"] != _digest(order)
            or type(entry["status_before_sha256"]) is not str or len(entry["status_before_sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in entry["status_before_sha256"])):
        raise ValueError("selected delivery failure lacks its exact original closure")
    original = (*authorities[:-1], {"order": order, "run": entry["before_run"]})
    evidence = {"version": "tpe-delivery-" + category + "-evidence-v1", "run_id": root.name,
                "stage": stage, "phase": "canceled" if outcome == "canceled" else bill["phase"], "bill_field": field,
                "bill_sha256": _digest(bill), "authority_sha256": _digest(original),
                **{key: bill[key] for key in ("charged_seconds", "remaining_seconds", "reserved_epochs")},
                "closure_authorized": False, "recovery_authorized": False, "writes_performed": False}
    if (datetime.fromisoformat(entry["finished_at"]).tzinfo is None or entry["evidence"] != evidence
            or [_read(path) for path in paths] != raw):
        raise ValueError("selected delivery closure changed its ancestors or latest bill")
    return entry


def _following_stages(root, order, selected):
    """Name exact later intents without treating them as stopped or successful."""
    from dsnnml.service.linux_tpe_binding import _digest
    from dsnnml.service.tpe_export_supervision import _export_binding
    from dsnnml.service.tpe_publication import _publication_binding

    request = _request_for(root, order)
    _, export = _export_binding(request, order, selected)
    if _read(root / "tpe-export-supervision-start.json") != _bytes(export):
        raise ValueError("selection history export identity changed")
    result = [export]
    if os.path.lexists(root / "tpe-publication-supervision-start.json"):
        bill = _decode(_read(root / "tpe-publication-source-bill.json"))
        _, publication = _publication_binding(request, order, bill)
        if _read(root / "tpe-publication-supervision-start.json") != _bytes(publication):
            raise ValueError("selection history publication identity changed")
        result.append(publication)
    if os.path.lexists(root / "tpe-finalization-start.json"):
        from dsnnml.service.tpe_finalization_supervision import _bound

        baseline = _decode(_read(root / "tpe-finalization-baseline.json"))
        _, finalization = _bound(request, order, baseline)
        source = baseline["authorities"][-1]["run"]
        if (len(result) != 2 or _read(root / "tpe-finalization-start.json") != _bytes(finalization)
                or source["tpe_selection_settlement"].get("reservation_sha256") != hashlib.sha256(_bytes(selected)).hexdigest()
                or source.get("tpe_export_settlement") != bill):
            raise ValueError("selection history finalization intent differs from published source")
        result.append(finalization)
    selection = _decode(_read(root / "tpe-selection-exit.json"))["stopped"]["linux"]["launch"]
    for binding in result:
        directory = root / ".linux-tpe-stages" / _digest(binding)
        if os.path.lexists(directory):
            if directory.resolve(strict=True) != directory or not directory.is_dir():
                raise ValueError("selection following stage is redirected")
            # An armed intent may not yet have launched. If launched, it must
            # belong to this same original service, not a reconstructed owner.
            if os.path.lexists(directory / "launch.json"):
                launch = _decode(_read(directory / "launch.json"))
                if (launch.get("owner") != selection["owner"]
                        or launch.get("supervision_binding_sha256") != _digest(binding)
                        or type(launch.get("started_ns")) is not int
                        or launch["started_ns"] < selection["started_ns"]):
                    raise ValueError("selection following stage changed its original owner")
    return tuple(result)


def _historical_export_budget(repository, request, order):
    """Reprove earlier selection against actual downstream state, never a proxy."""
    details = _inspect_stopped(repository, request, order, export_history=True)
    root, before, baseline, _, _ = details
    authorities = capture_delivery_authorities(repository, before)
    report = _completed_bill(repository, *details, export_history=True)
    saved = before["run"].get(BILL)
    if report != saved or report["remaining_seconds"] <= 0 or report["time_budget_exhausted"]:
        raise ValueError("selection history budget is unsettled or exhausted")
    from dsnnml.service.tpe_export_supervision import load_export_reservation

    selected = load_export_reservation(repository, request, order)
    original = [*authorities[:-1], {"order": order, "run": {**baseline["authorities"][-1]["run"],
                                                            FIELD: selected, BILL: saved}}]
    expected = {"version": "tpe-selection-export-budget-v1", "run_id": root.name,
                "source_identity": report["source_identity"],
                "authority_sha256": hashlib.sha256(_bytes(original)).hexdigest(),
                "selection_bill_sha256": hashlib.sha256(_bytes(saved)).hexdigest(),
                "reservation_sha256": report["reservation_sha256"], "response_sha256": report["response_sha256"],
                "baseline_sha256": report["baseline_sha256"], "stopped_receipt_sha256": report["stopped_receipt_sha256"],
                "charged_seconds": report["charged_seconds"], "remaining_seconds": report["remaining_seconds"],
                "reserved_epochs": report["reserved_epochs"], "export_authorized": False}
    check_delivery_authorities(repository, authorities)
    if (_inspect_stopped(repository, request, order, export_history=True) != details
            or _completed_bill(repository, *details, export_history=True) != report):
        raise ValueError("selection export history changed during inspection")
    return expected


def prepare_selection_export_budget(repository, request, order, *, _precommit_check=None):
    """Bind one immutable pre-export budget under the full ancestor transaction.

    This only prepares evidence; it cannot launch export or change Run state.
    A late failure retains the intent, which must pass fresh checks on replay.
    """
    from dsnnml.service.tpe_cancellation import DurableTPECancellation

    root, _ = _binding(request, order)
    token = DurableTPECancellation(repository, root.parent, root.name)

    def check_cancellation():
        if token.is_requested:
            raise ValueError("canceled selection cannot prepare an export budget")

    check_cancellation()
    expected = inspect_selection_export_budget(repository, request, order)
    authorities = capture_delivery_authorities(repository, repository.get_run_with_order(root.name))
    if hashlib.sha256(_bytes(authorities)).hexdigest() != expected["authority_sha256"]:
        raise ValueError("selection export budget authority changed")
    path = root / "tpe-selection-export-budget.json"
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        if _precommit_check is not None:
            _precommit_check()
        check_cancellation()
        if inspect_selection_export_budget(repository, request, order) != expected:
            raise ValueError("selection export budget changed before binding")
        reused = os.path.lexists(path)
        if reused:
            if _read(path) != _bytes(expected):
                raise ValueError("existing selection export budget cannot be replaced")
        else:
            _publish(path, expected)
        if load_selection_export_budget(repository, request, order) != expected:
            raise ValueError("selection export budget changed before commit")
        check_cancellation()
        repository._assert_authority(connection, authorities)
    return expected, reused


def _failure_evidence(authorities, bill, run_id):
    return {"version": "linux-tpe-selection-failure-v1", "run_id": run_id, "stage": "selection",
            "phase": "canceled" if bill["phase"] == "canceled" else "failed",
            "authority_sha256": hashlib.sha256(_bytes(authorities)).hexdigest(),
            "bill_sha256": hashlib.sha256(_bytes(bill)).hexdigest(),
            "stage_prefix_sha256": bill["stage_prefix_sha256"],
            "charged_seconds": bill["charged_seconds"], "remaining_seconds": bill["remaining_seconds"],
            "reserved_epochs": bill["reserved_epochs"], "training_performed": False, "recovery_authorized": False}


def _closed_entry(root, record, authorities, *, _pending_replica=False):
    """Bind lifecycle only; callers must separately reprove original stop and cost."""
    from datetime import datetime

    from dsnnml.service.tpe_failure_completion import _final

    directory = root / DIRECTORY
    paths = (directory / "entry.json", directory / "run.json", root / "status.json")
    raw = [_read(path) for path in paths]
    entry = _decode(raw[0])
    run, order = record["run"], record["order"]
    terminal = "canceled" if isinstance(run.get(BILL), dict) and run[BILL].get("phase") == "canceled" else "failed"
    keys = {"version", "run_id", "before_run", "evidence", "order_sha256", "status_before_sha256", "finished_at", "error"}
    if terminal == "canceled":
        keys.add("terminal_status")
    if (directory.resolve(strict=True) != directory or run.get("status") != terminal
            or type(entry) is not dict or set(entry) != keys or entry.get("terminal_status", "failed") != terminal
            or entry["version"] != "tpe-failure-completion-v1" or entry["run_id"] != root.name
            or type(entry["before_run"]) is not dict or entry["before_run"].get("status") != "running"
            or type(entry["before_run"].get(BILL)) is not dict
            or entry["before_run"][BILL].get("settlement_performed") is not True
            or type(entry["finished_at"]) is not str or type(entry["error"]) is not str or not entry["error"].strip()
            or _final(entry) != run or raw[0] != _bytes(entry) or raw[1] != _bytes(run)
            or type(_pending_replica) is not bool
            or type(entry["status_before_sha256"]) is not str or len(entry["status_before_sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in entry["status_before_sha256"])
            or (raw[2] != raw[1] and not (_pending_replica
                and hashlib.sha256(raw[2]).hexdigest() == entry["status_before_sha256"]))
            or entry["order_sha256"] != hashlib.sha256(_bytes(order)).hexdigest()):
        raise ValueError("selection failure lacks its exact original closure")
    original = (*authorities[:-1], {"order": order, "run": entry["before_run"]})
    if (datetime.fromisoformat(entry["finished_at"]).tzinfo is None
            or entry["evidence"] != _failure_evidence(original, entry["before_run"][BILL], root.name)
            or [_read(path) for path in paths] != raw):
        raise ValueError("selection closed lifecycle or ancestor binding changed")
    return entry


def _inspect_replica_stop(repository, jobs_root, run_id):
    """Reprove stop/cost before mirroring a committed Run, not a recovery permit.

    Full numerical history still requires the normal strict inspector after
    replication. This reads only the exact pinned old replica; normal readers
    continue to require the completed replica and cannot opt into this mode.
    """
    from pathlib import Path

    from dsnnml.service.linux_tpe_binding import read_formal

    before = repository.get_run_with_order(run_id)
    authorities = capture_delivery_authorities(repository, before)
    root = Path(jobs_root).absolute() / run_id
    entry = _closed_entry(root, before, authorities, _pending_replica=True)
    paths = _paths(root)
    raw = [_read(path) for path in paths]
    baseline, start, receipt = [_decode(value) for value in raw]
    request = _request_for(root, before["order"])
    _, binding = _selection_binding(request, before["order"], baseline)
    source_run = {key: value for key, value in entry["before_run"].items() if key not in (FIELD, BILL)}
    if (start != binding or raw[:2] != [_bytes(baseline), _bytes(binding)]
            or receipt != read_formal(root, binding, paths[2].name)
            or receipt.get("binding") != binding or receipt.get("recovery_authorized") is not False
            or baseline["authorities"] != [*authorities[:-1], {"order": before["order"], "run": source_run}]):
        raise ValueError("selection replica lacks its original stopped authority")
    stopped = receipt["stopped"]
    report = dict(source_sha256=hashlib.sha256(_bytes(baseline["source"])).hexdigest(),
                  baseline_sha256=binding["baseline_sha256"], receipt_sha256=hashlib.sha256(raw[2]).hexdigest(),
                  elapsed_seconds_upper_bound=stopped["elapsed_seconds"],
                  exitcode=stopped["tree"]["exitcode"], timed_out=stopped["timed_out"])
    _interrupted_bill(repository, root, {**before, "run": entry["before_run"]}, baseline, binding, report)
    check_delivery_authorities(repository, authorities)
    if (repository.get_run_with_order(run_id) != before or [_read(path) for path in paths] != raw
            or _closed_entry(root, before, authorities, _pending_replica=True) != entry
            or read_formal(root, binding, paths[2].name) != receipt):
        raise ValueError("selection replica original proof changed")


def _inspect_failure(repository, jobs_root, run_id, *, cancellation_token, closed):
    from pathlib import Path

    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.tpe_order_contract import prepare_tpe_order

    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_selection_failure_inspection")
    before = repository.get_run_with_order(run_id)
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token)
    root = Path(jobs_root).absolute() / run_id
    context = prepare_tpe_order(before["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    bill = inspect_interrupted_selection(repository, request, before["order"], _closed=closed)
    if bill["settlement_performed"] is not True or before["run"].get(BILL) != bill:
        raise ValueError("selection failure requires its persisted original bill")
    evidence = _failure_evidence(authorities, bill, run_id)
    if closed:
        _closed_entry(root, before, authorities)
    check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
    return evidence


def inspect_selection_failure(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect_failure(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=False)


def inspect_closed_selection_failure(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect_failure(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=True)


def close_selection_failure(repository, jobs_root, run_id, *, error, cancellation_token=None):
    """Close only proved interrupted selection; preserve training and all budgets."""
    from dsnnml.service.tpe_failure_completion import _close_failure

    if repository.get_run(run_id).get("status") in {"failed", "canceled"}:
        _inspect_replica_stop(repository, jobs_root, run_id)

    def recheck():
        inspect_selection_failure(repository, jobs_root, run_id)

    class FinalRecheck:
        def raise_if_requested(self, point):
            if cancellation_token is not None:
                cancellation_token.raise_if_requested(point)
            if point == "tpe_failure_before_commit":
                recheck()
            if point == "tpe_failure_before_status_replace":
                _inspect_replica_stop(repository, jobs_root, run_id)

    return _close_failure(repository, jobs_root, run_id, error=error, cancellation_token=FinalRecheck(),
        directory_name=DIRECTORY, inspect_running=inspect_selection_failure,
        inspect_closed=inspect_closed_selection_failure, precommit_check=recheck,
        terminal_status="canceled" if repository.get_run(run_id).get(BILL, {}).get("phase") == "canceled" else "failed")
