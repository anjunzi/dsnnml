"""Original Linux selection supervision and interrupted cost, never a retry permit.

The ordinary controllers do not use this stage until cost settlement and all
recovery windows are qualified. Never reconstruct an owner from saved files.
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
        _publish(_paths(self.root)[2], {"binding": self.binding, "stopped": stopped, "recovery_authorized": False})
        self.recorded = True


def inspect_selection_stopped(repository, request, order):
    """Read exact original guardian evidence, without settling or authorizing."""
    details = _inspect_stopped(repository, request, order)
    if BILL in details[1]["run"]:
        saved = details[1]["run"][BILL]
        reader = _completed_bill if isinstance(saved, dict) and saved.get("phase") == "selected" else _interrupted_bill
        reader(repository, *details)
    return details[-1]


def _inspect_stopped(repository, request, order, *, closed=False):
    from dsnnml.service.linux_tpe_binding import read_formal

    root, _ = _binding(request, order)
    paths = _paths(root)
    raw = [_read(path) for path in paths]
    baseline, start, receipt = [_decode(value) for value in raw]
    _, binding = _selection_binding(request, order, baseline)
    if (start != binding or raw[0] != _bytes(baseline) or raw[1] != _bytes(binding)
            or type(receipt) is not dict or set(receipt) != {"binding", "stopped", "recovery_authorized"}
            or receipt["binding"] != binding or receipt["recovery_authorized"] is not False):
        raise ValueError("selection stop differs from its original start")
    formal = read_formal(root, binding, paths[2].name)
    if formal != receipt:
        raise ValueError("selection formal receipt changed")
    before = repository.get_run_with_order(root.name)
    authorities = capture_delivery_authorities(repository, before)
    if type(closed) is not bool or before["run"].get("status") != ("failed" if closed else "running"):
        raise ValueError("selection inspection requires its exact lifecycle")
    entry = _closed_entry(root, before, authorities) if closed else None
    original = baseline["authorities"]
    running = entry["before_run"] if closed else before["run"]
    current_run = {key: value for key, value in running.items() if key not in (FIELD, BILL)}
    if (list(authorities[:-1]) != original[:-1] or before["order"] != order
            or original[-1] != {"order": order, "run": current_run}
            or current_run.get("status") != "running"):
        raise ValueError("selection source or ancestor authority changed")
    _, source = _delivery_source(repository, root.parent, root.name, None, _historical=closed)
    if source != baseline["source"]:
        raise ValueError("selection completed training evidence changed")
    stopped = receipt["stopped"]
    check_delivery_authorities(repository, authorities)
    if ([_read(path) for path in paths] != raw or read_formal(root, binding, paths[2].name) != formal
            or _delivery_source(repository, root.parent, root.name, None, _historical=closed)[1] != source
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
    """Only the exact uncommitted claim and original owner-loss prefix qualify."""
    from dsnnml.service.linux_tpe_binding import _digest
    from dsnnml.service.linux_tpe_reconcile import _training_handoff
    from dsnnml.service.tpe_cancellation import DurableTPECancellation
    from dsnnml.service.tpe_stage_cancellation import require_export_unstarted

    run, source = before["run"], baseline["source"]
    claim = {"version": "tpe-delivery-reservation-v1", "phase": "verifying",
             "run_id": root.name, "delivery_authorized": False}
    if (run.get(FIELD) != claim or stopped["exitcode"] == 0
            or DurableTPECancellation(repository, root.parent, root.name).is_requested):
        raise ValueError("selection interruption requires its uncommitted non-canceled claim")
    # The exact verifying claim above is not an export reservation. Reuse only
    # the existing no-later-delivery guard, not its completed-selection rule.
    require_export_unstarted(root, {key: value for key, value in run.items() if key != FIELD})
    names = (("tpe-supervised-exit.json",) if run["attempt"] == 1 else
             ("tpe-retry-verification-exit.json", "tpe-retry-preparation-exit.json", "tpe-retry-supervised-exit.json"))
    prefix = _training_handoff(root, binding, names=(*names, "tpe-selection-exit.json"))
    if (prefix[-1][2]["response_sha256"] is not None
            or os.path.lexists(root / ".linux-tpe-stages" / _digest(binding) / "response.json")):
        raise ValueError("selection interruption cannot replace a returned response")
    upper = stopped["elapsed_seconds_upper_bound"]
    charged = source["charged_seconds"] + upper
    if not _seconds(charged):
        raise ValueError("selection cumulative cost is not finite")
    report = {"version": "tpe-selection-settlement-v1", "run_id": root.name,
              "phase": "interrupted", "source_identity": source["identity"],
              "source_sha256": stopped["source_sha256"], "baseline_sha256": stopped["baseline_sha256"],
              "stopped_receipt_sha256": stopped["receipt_sha256"],
              "stage_prefix_sha256": hashlib.sha256(_bytes(prefix)).hexdigest(),
              "supervised_elapsed_seconds": upper, "charged_seconds": charged,
              "remaining_seconds": max(0., source["remaining_seconds"] - upper),
              "reserved_epochs": source["reserved_epochs"],
              "time_budget_exhausted": upper >= source["remaining_seconds"],
              "exitcode": stopped["exitcode"], "timed_out": stopped["timed_out"],
              "settlement_performed": BILL in run, "recovery_authorized": False}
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


def _completed_bill(repository, root, before, baseline, binding, stopped):
    """Account a returned selected result, not an interruption or export permit."""
    from dsnnml.service.linux_tpe_binding import _digest
    from dsnnml.service.linux_tpe_reconcile import _training_handoff
    from dsnnml.service.node_runner import NodeExecutionResult
    from dsnnml.service.tpe_stage_cancellation import _preexport_bill, require_export_unstarted

    run, source = before["run"], baseline["source"]
    require_export_unstarted(root, run)
    if stopped["exitcode"] != 0 or stopped["timed_out"]:
        raise ValueError("completed selection requires its normal stopped worker")
    selected = _preexport_bill(repository, root, run, None)
    if selected != run.get(FIELD) or selected.get("phase") != "reserved":
        raise ValueError("completed selection lacks its committed numerical result")
    names = (("tpe-supervised-exit.json",) if run["attempt"] == 1 else
             ("tpe-retry-verification-exit.json", "tpe-retry-preparation-exit.json", "tpe-retry-supervised-exit.json"))
    prefix = _training_handoff(root, binding, names=(*names, "tpe-selection-exit.json"),
                               _sealed=True, _owner_stopped=False)
    path = root / ".linux-tpe-stages" / _digest(binding) / "response.json"
    raw = _read(path)
    response = _decode(raw)
    response_sha = hashlib.sha256(raw).hexdigest()
    if (type(response) is not dict or set(response) != {"schema_version", "request_id", "status", "result"}
            or response["schema_version"] != "1.0" or response["request_id"] != binding["request_id"]
            or response["status"] != "succeeded" or prefix[-1][2]["response_sha256"] != response_sha
            or NodeExecutionResult.from_transport_dict(response["result"]).outputs != selected):
        raise ValueError("completed selection differs from its original successful response")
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


def inspect_completed_selection(repository, request, order):
    """Reprove the normal return and full elapsed cost; do not authorize delivery."""
    details = _inspect_stopped(repository, request, order)
    report = _completed_bill(repository, *details)
    if _inspect_stopped(repository, request, order) != details or _completed_bill(repository, *details) != report:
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


def inspect_selection_export_budget(repository, request, order):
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
    report = inspect_completed_selection(repository, request, order)
    if (report != saved or report["remaining_seconds"] <= 0 or report["time_budget_exhausted"]):
        raise ValueError("selection export budget is changed or exhausted")
    check_delivery_authorities(repository, authorities)
    return {"version": "tpe-selection-export-budget-v1", "run_id": request.runtime.run_id,
            "source_identity": report["source_identity"],
            "authority_sha256": hashlib.sha256(_bytes(authorities)).hexdigest(),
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
    expected = inspect_selection_export_budget(repository, request, order)
    if raw != _bytes(expected) or _read(path) != raw:
        raise ValueError("selection export budget differs from current original evidence")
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
            "phase": "failed", "authority_sha256": hashlib.sha256(_bytes(authorities)).hexdigest(),
            "bill_sha256": hashlib.sha256(_bytes(bill)).hexdigest(),
            "stage_prefix_sha256": bill["stage_prefix_sha256"],
            "charged_seconds": bill["charged_seconds"], "remaining_seconds": bill["remaining_seconds"],
            "reserved_epochs": bill["reserved_epochs"], "training_performed": False, "recovery_authorized": False}


def _closed_entry(root, record, authorities):
    """Bind lifecycle only; callers must separately reprove original stop and cost."""
    from datetime import datetime

    from dsnnml.service.tpe_failure_completion import _final

    directory = root / DIRECTORY
    paths = (directory / "entry.json", directory / "run.json", root / "status.json")
    raw = [_read(path) for path in paths]
    entry = _decode(raw[0])
    run, order = record["run"], record["order"]
    if (directory.resolve(strict=True) != directory or run.get("status") != "failed"
            or type(entry) is not dict or set(entry) != {"version", "run_id", "before_run", "evidence",
                "order_sha256", "status_before_sha256", "finished_at", "error"}
            or entry["version"] != "tpe-failure-completion-v1" or entry["run_id"] != root.name
            or type(entry["before_run"]) is not dict or entry["before_run"].get("status") != "running"
            or type(entry["before_run"].get(BILL)) is not dict
            or entry["before_run"][BILL].get("settlement_performed") is not True
            or type(entry["finished_at"]) is not str or type(entry["error"]) is not str or not entry["error"].strip()
            or _final(entry) != run or raw[0] != _bytes(entry) or raw[1] != _bytes(run) or raw[2] != raw[1]
            or entry["order_sha256"] != hashlib.sha256(_bytes(order)).hexdigest()):
        raise ValueError("selection failure lacks its exact original closure")
    original = (*authorities[:-1], {"order": order, "run": entry["before_run"]})
    if (datetime.fromisoformat(entry["finished_at"]).tzinfo is None
            or entry["evidence"] != _failure_evidence(original, entry["before_run"][BILL], root.name)
            or [_read(path) for path in paths] != raw):
        raise ValueError("selection closed lifecycle or ancestor binding changed")
    return entry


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

    def recheck():
        inspect_selection_failure(repository, jobs_root, run_id)

    class FinalRecheck:
        def raise_if_requested(self, point):
            if cancellation_token is not None:
                cancellation_token.raise_if_requested(point)
            if point == "tpe_failure_before_commit":
                recheck()

    return _close_failure(repository, jobs_root, run_id, error=error, cancellation_token=FinalRecheck(),
        directory_name=DIRECTORY, inspect_running=inspect_selection_failure,
        inspect_closed=inspect_closed_selection_failure, precommit_check=recheck)
