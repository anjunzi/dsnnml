"""Owned training-retry preparation stops, not numerical or budget approval.

Use callbacks only from the supervisor holding the real process/Job handles.
The baseline pins the entire same-order ancestry before verification or import.
"""

import copy
import hashlib
import os
from dataclasses import replace

from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _publish
from dsnnml.service.tpe_delivery_audit import reuse_multi_preparation_source
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import CONTRACT, MULTI_CONTRACT
from dsnnml.service.tpe_retry_plan import plan_multi_tpe_retry, plan_tpe_retry
from dsnnml.service.tpe_retry_preparation import _stable
from dsnnml.service.tpe_retry_reservation import FIELD
from dsnnml.service.tpe_supervision import _binding, _validate_stop

SUCCESS = "tpe_retry_preparation_success"
SETTLEMENT = "tpe_retry_preparation_settlement"


def inspect_multi_retry_preparation_failure(repository, request, order, baseline, *, stage, mode,
                                            cancellation_token=None, _historical=False, _closed_status="failed"):
    """Account stopped vector preparation; never approve imported checkpoints."""
    return inspect_retry_preparation_failure(repository, request, order, baseline, stage=stage, mode=mode,
        cancellation_token=cancellation_token, _historical=_historical, _closed_status=_closed_status, _multi=True)


def inspect_retry_preparation_failure(repository, request, order, baseline, *, stage, mode,
                                      cancellation_token=None, _historical=False, _closed_status="failed", _multi=False):
    """Propose stopped verification/import costs, never approve partial imports.

    Explicit modes distinguish no claim, an interrupted claim, a committed
    failure, an unconfirmed result and scalar Linux sealed-stage owner loss.
    Source numerical proof remains valid; corrupt evidence is not converted
    into a zero-cost retry. This function performs no writes.
    """
    if type(_historical) is not bool:
        raise ValueError("historical preparation mode must be boolean")
    if _closed_status not in {"failed", "canceled"} or (_closed_status == "canceled" and not _historical):
        raise ValueError("closed preparation status requires an actual historical lifecycle")
    modes = {"unclaimed", "interrupted", "failed", "committed_unconfirmed"} | (
        {"sealed_unstarted"} if not _multi else set())
    if mode not in modes:
        raise ValueError("preparation failure requires a supported explicit stop mode")
    root, binding = _stage_binding(request, order, baseline, stage, _multi=_multi)
    sealed = mode == "sealed_unstarted"

    def handoff():
        from dsnnml.service.linux_tpe_reconcile import inspect_sealed_preparation_handoff

        return inspect_sealed_preparation_handoff(root, binding, stage)

    def observe():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_retry_preparation_failure")
        original_handoff = handoff() if sealed else None
        before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
        records = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                                _contract=MULTI_CONTRACT if _multi else CONTRACT)
        original = baseline["authorities"]
        initial, run = original[-1]["run"], before["run"]
        closed = None
        lifecycle = set()
        if _historical:
            from dsnnml.service.tpe_delivery_preparation_supervision import _closed_stage_status

            closed = _closed_stage_status(root, before, status=_closed_status)
            saved = run.get(SETTLEMENT)
            if (not isinstance(saved, dict) or saved.get("settlement_performed") is not True
                    or saved.get("stage") != stage or saved.get("phase") != mode
                    or saved.get("baseline_sha256") != binding["baseline_sha256"]):
                raise ValueError("closed preparation lacks its bound protected failure bill")
            lifecycle = {"status", "finished_at", "error"}
        current = run.get(FIELD)
        expected_run = {**initial, FIELD: current} if FIELD in run else initial
        if sealed:
            expected_run = {**expected_run, SUCCESS: run.get(SUCCESS)}
        if SETTLEMENT in run:
            expected_run = {**expected_run, SETTLEMENT: run[SETTLEMENT]}
        expected_run = {**expected_run, **{key: run.get(key) for key in lifecycle}}
        if mode == "unclaimed" and (_bytes({k: v for k, v in run.items() if k not in lifecycle | {SETTLEMENT}})
                                   != _bytes({k: v for k, v in initial.items() if k not in lifecycle})):
            raise ValueError("unclaimed preparation failure changed its original Run")
        if (before["order"] != order or run.get("status") != (_closed_status if _historical else "running") or initial.get("status") != "running"
                or _bytes(records[:-1]) != _bytes(original[:-1]) or _bytes(run) != _bytes(expected_run)):
            raise ValueError("preparation failure authority differs from its baseline")
        allowed = set() if stage == "verification" else {FIELD, SUCCESS}
        if any(key.startswith("tpe_") and key not in allowed for key in initial):
            raise ValueError("preparation failure baseline already consumed another stage")
        source_id = original[-2]["run"]["job_id"]
        planner = plan_multi_tpe_retry if _multi else plan_tpe_retry
        plan = planner(repository, root.parent, source_id, root.name, cancellation_token=cancellation_token,
                       _historical=_historical)
        stopped = inspect_retry_preparation_stopped(request, order, baseline, stage=stage, _multi=_multi)
        if stage == "verification":
            budget = plan["authority"]
            base = {"version": "tpe-multi-retry-reservation-v1" if _multi else "tpe-retry-reservation-v1", "phase": "verifying",
                    "source_run_id": source_id, "child_run_id": root.name, "recovery_authorized": False}
        else:
            reserved = initial.get(FIELD)
            if (not isinstance(reserved, dict) or reserved.get("phase") != "reserved"
                    or _stable(reserved.get("plan", {})) != _stable(plan)
                    or set(initial.get(SUCCESS, {})) != {"verification"}):
                raise ValueError("failed import requires its sealed original verification")
            budget = (_closed_verification_budget(request, order, initial, records, plan, _multi=_multi) if _historical else
                      load_retry_verification_budget(repository, request, order, reserved,
                                                     cancellation_token=cancellation_token, _multi=_multi))
            base = {**reserved, "phase": "preparing"}
        elapsed, error = None, None
        expected = initial.get(FIELD) if mode == "unclaimed" else base
        committed_cost = None
        if mode == "committed_unconfirmed" or sealed:
            if not sealed and stopped["exitcode"] == 0 and not stopped["timed_out"]:
                raise ValueError("unconfirmed committed preparation requires an abnormal owned stop")
            if stage == "verification":
                committed_cost = _verification_cost_report(current, plan, stopped, binding,
                                                             _multi=_multi, _allow_abnormal=not sealed)
            else:
                if not isinstance(current, dict) or current.get("phase") != "prepared":
                    raise ValueError("unconfirmed import requires its committed prepared result")
                _check_import_accounting(current, reserved, budget)
                committed_cost = _import_cost_report(current, budget, stopped, binding, _allow_abnormal=not sealed)
            if sealed:
                if stage == "verification":
                    expected_ledger = {"verification": _verification_entry(current, committed_cost)}
                else:
                    imports, inherited = _import_evidence(root, order, plan, cancellation_token)
                    if (_bytes(current["imports"]) != _bytes(imports)
                            or _bytes(current["inherited_journal"]) != _bytes(inherited)):
                        raise ValueError("sealed import differs from its actual numerical evidence")
                    expected_ledger = {**initial[SUCCESS], "preparation": _import_entry(current, committed_cost)}
                if _bytes(run.get(SUCCESS)) != _bytes(expected_ledger):
                    raise ValueError("sealed preparation differs from its original successful ledger")
            elapsed = committed_cost["observed_seconds"]
            expected = current  # Exact accounting checked above; imports remain unapproved.
        if mode == "failed":
            elapsed = current.get(stage + "_elapsed_seconds") if isinstance(current, dict) else None
            error = current.get("error_type") if isinstance(current, dict) else None
            if (not _seconds(elapsed) or elapsed > stopped["elapsed_seconds_upper_bound"]
                    or not isinstance(error, str) or not 1 <= len(error) <= 128):
                raise ValueError("preparation failure has invalid observed time or error")
            expected = {**base, "phase": stage + "_failed", stage + "_elapsed_seconds": elapsed, "error_type": error}
            if stage == "preparation":
                expected.update(charged_seconds=budget["charged_seconds"] + elapsed,
                                remaining_seconds=max(0., budget["remaining_seconds"] - elapsed))
        if _bytes(current) != _bytes(expected):
            raise ValueError("preparation failure outcome differs from explicit mode")
        if _closed_status == "canceled" and (mode != "failed" or error != "CancellationRequested"):
            raise ValueError("canceled preparation requires its recorded cancellation exception")
        upper = stopped["elapsed_seconds_upper_bound"]
        charged, remaining = budget["charged_seconds"] + upper, max(0., budget["remaining_seconds"] - upper)
        epochs = budget.get("reserved_epochs")
        if committed_cost is not None:
            charged, remaining, epochs = (committed_cost[key] for key in ("charged_seconds", "remaining_seconds", "reserved_epochs"))
        if (not all(_seconds(value) for value in (charged, remaining))
                or type(epochs) is not int or epochs < 0):
            raise ValueError("preparation failure cumulative budget invalid")
        check_delivery_authorities(repository, records, cancellation_token=cancellation_token)
        if sealed and handoff() != original_handoff:
            raise ValueError("sealed preparation handoff changed during accounting")
        report = {"version": "tpe-retry-preparation-failure-cost-v1", "stage": stage, "phase": mode,
                  "source_run_id": source_id, "child_run_id": root.name,
                  "baseline_sha256": binding["baseline_sha256"], "stopped_receipt_sha256": stopped["receipt_sha256"],
                  "source_identity": plan["authority"]["identity"],
                  "stage_seconds_observed": elapsed, "stage_seconds_upper_bound": upper,
                  "charged_seconds": charged, "remaining_seconds": remaining, "reserved_epochs": epochs,
                  "time_budget_exhausted": remaining == 0, "error_type": error,
                  "settlement_performed": False, "recovery_authorized": False, "import_authorized": False}
        if committed_cost is not None:
            report["committed_result_sha256"] = hashlib.sha256(_bytes(current)).hexdigest()
        return before, _stable(plan), stopped, closed, report

    observed = observe()
    if observe() != observed:
        raise ValueError("preparation failure evidence changed during inspection")
    _bytes(observed[-1])
    saved = observed[0]["run"].get(SETTLEMENT)
    if saved is not None and saved != {**observed[-1], "settlement_performed": True}:
        raise ValueError("preparation failure differs from its protected settlement")
    return observed[-1]


def _closed_verification_budget(request, order, initial, records, plan, *, _multi=False):
    """Authenticate the original verification without fabricating a live Run."""
    root, _ = _binding(request, order, multi=_multi)
    baseline = _decode(_read(_paths(root, "verification")[0]))
    _, binding = _stage_binding(request, order, baseline, "verification", _multi=_multi)
    original = baseline["authorities"][-1]["run"]
    entry = initial[SUCCESS]["verification"]
    reserved = initial[FIELD]
    if (_bytes(baseline["authorities"][:-1]) != _bytes(records[:-1])
            or any(key.startswith("tpe_") for key in original)
            or original.get("status") != "running"
            or _bytes(initial) != _bytes({**original, FIELD: reserved, SUCCESS: {"verification": entry}})):
        raise ValueError("closed import verification baseline changed")
    stopped = inspect_retry_preparation_stopped(request, order, baseline, stage="verification", _multi=_multi)
    report = _verification_cost_report(reserved, plan, stopped, binding, _multi=_multi)
    if entry != _verification_entry(reserved, report):
        raise ValueError("closed import verification differs from its protected ledger")
    return {**report, "settlement_performed": True}


def inspect_closed_retry_preparation_failure(repository, request, order, *, cancellation_token=None, _multi=False):
    """Revalidate an already closed failure bill; never close, settle or dispatch."""
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    saved = before["run"].get(SETTLEMENT) if isinstance(before, dict) else None
    if not isinstance(saved, dict) or before["run"].get("status") != "failed":
        raise ValueError("closed preparation requires an actual failed Run and protected bill")
    root, _ = _binding(request, order, multi=_multi)
    baseline = _decode(_read(_paths(root, saved.get("stage"))[0]))
    report = inspect_retry_preparation_failure(repository, request, order, baseline, stage=saved["stage"],
        mode=saved.get("phase"), cancellation_token=cancellation_token, _historical=True, _multi=_multi)
    if not _multi and "linux" in _decode(_read(_paths(root, saved["stage"])[2]))["stopped"]:
        from dsnnml.service.linux_tpe_reconcile import inspect_closed_preparation_handoff

        inspect_closed_preparation_handoff(repository, root, request, order, baseline, report,
                                             cancellation_token=cancellation_token)
    if repository.get_run_with_order(request.runtime.run_id) != before:
        raise ValueError("closed preparation changed during inspection")
    return report


@reuse_multi_preparation_source
def inspect_closed_multi_retry_preparation_source(repository, workspace, source_id, expected_identity, *, cancellation_token=None):
    return inspect_closed_retry_preparation_source(repository, workspace, source_id, expected_identity,
                                                   cancellation_token=cancellation_token, _multi=True)


def inspect_closed_retry_preparation_source(repository, workspace, source_id, expected_identity, *, cancellation_token=None, _multi=False):
    """Keep the failed direct parent bill while pinning its proven numeric ancestor."""
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order, prepare_tpe_order
    from dsnnml.service.tpe_supervision import (
        inspect_stopped_multi_tpe_retry,
        inspect_stopped_tpe_retry,
    )

    before = copy.deepcopy(repository.get_run_with_order(source_id))
    records = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                            _contract=MULTI_CONTRACT if _multi else CONTRACT)
    if len(records) < 2 or before["run"].get("status") != "failed":
        raise ValueError("preparation source requires its real failed ancestry")
    specification = (prepare_multi_tpe_order if _multi else prepare_tpe_order)(before["order"], workspace, source_id)
    context = specification["context"]
    request = NodeExecutionRequest(f"{source_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    root, _ = _binding(request, before["order"], multi=_multi)
    parent_id = records[-2]["run"]["job_id"]

    def observe():
        bill = inspect_closed_retry_preparation_failure(repository, request, before["order"], cancellation_token=cancellation_token, _multi=_multi)
        prior = (inspect_stopped_multi_tpe_retry if _multi else inspect_stopped_tpe_retry)(repository, root.parent, parent_id, source_id,
                                                                                       cancellation_token=cancellation_token, _historical=True)
        numeric_id = prior.get("checkpoint_source_run_id", parent_id)
        if (bill["source_identity"] != expected_identity or prior["identity"] != expected_identity
                or numeric_id not in {record["run"]["job_id"] for record in records[:-1]}
                or bill["charged_seconds"] < prior["charged_seconds"]
                or bill["remaining_seconds"] > prior["remaining_seconds"]
                or bill["reserved_epochs"] < prior["reserved_epochs"]
                or bill["reserved_epochs"] > specification["max_reserved_epochs"]):
            raise ValueError("preparation source budget or numerical ancestor differs")
        check_delivery_authorities(repository, records, cancellation_token=cancellation_token)
        return bill, prior, numeric_id

    observed = observe()
    if observe() != observed:
        raise ValueError("preparation source changed during provenance inspection")
    bill, prior, numeric_id = observed
    return {**prior, "phase": "failed", "source_kind": "supervised_retry_preparation", "source_run_id": source_id,
            "source_terminal_phase": bill["stage"] + ":" + bill["phase"], "checkpoint_source_run_id": numeric_id,
            "charged_seconds": bill["charged_seconds"], "remaining_seconds": bill["remaining_seconds"],
            "reserved_epochs": bill["reserved_epochs"], "time_budget_exhausted": bill["time_budget_exhausted"],
            "remaining_epochs": specification["max_reserved_epochs"] - bill["reserved_epochs"],
            "epoch_budget_fully_reserved": bill["reserved_epochs"] == specification["max_reserved_epochs"],
            "preparation_failure_bill_sha256": hashlib.sha256(_bytes({**bill, "settlement_performed": True})).hexdigest(),
            "stopped_receipt_sha256": bill["stopped_receipt_sha256"], "recovery_authorized": False}


def settle_multi_retry_preparation_failure(repository, request, order, baseline, *, stage, mode, cancellation_token=None):
    return settle_retry_preparation_failure(repository, request, order, baseline, stage=stage, mode=mode,
                                             cancellation_token=cancellation_token, _multi=True)


def settle_retry_preparation_failure(repository, request, order, baseline, *, stage, mode,
                                     cancellation_token=None, _multi=False, _precommit_check=None):
    """Commit one fully revalidated failure bill, preserving original evidence."""
    before = capture_delivery_authorities(repository, repository.get_run_with_order(request.runtime.run_id),
                                           cancellation_token=cancellation_token, _contract=MULTI_CONTRACT if _multi else CONTRACT)
    report = inspect_retry_preparation_failure(repository, request, order, baseline, stage=stage, mode=mode,
                                                cancellation_token=cancellation_token, _multi=_multi)
    saved = {**report, "settlement_performed": True}
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_retry_preparation_before_settlement")
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, before)
        if _precommit_check is not None:
            _precommit_check()
        existing = before[-1]["run"].get(SETTLEMENT)
        if existing is not None and existing != saved:
            raise ValueError("preparation failure conflicts with committed settlement")
        if existing is None:
            repository._upsert_run(connection, {**before[-1]["run"], SETTLEMENT: saved})
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_retry_preparation_before_settlement_commit")
    return saved, existing is not None


def _verification_entry(result, report):
    return {"version": "tpe-retry-verification-success-v1", "result": copy.deepcopy(result),
            "report": {**copy.deepcopy(report), "settlement_performed": True}, "dispatch_authorized": False}


def _import_entry(result, report):
    return {"version": "tpe-retry-import-success-v1", "result": copy.deepcopy(result),
            "report": {**copy.deepcopy(report), "settlement_performed": True}, "dispatch_authorized": False}


def _paths(root, stage):
    if stage not in {"verification", "preparation"}:
        raise ValueError("training retry observation stage must be verification or preparation")
    return tuple(root / ("tpe-retry-" + stage + "-" + name + ".json") for name in ("baseline", "start", "exit"))


def _verification_budget_snapshot(root, run, reserved):
    """Select protected accounting; numerical validation remains mandatory."""
    if SUCCESS not in run and not any(os.path.lexists(path) for path in _paths(root, "verification")):
        return reserved
    ledger = run.get(SUCCESS)
    entry = ledger.get("verification") if isinstance(ledger, dict) else None
    report = entry.get("report") if isinstance(entry, dict) else None
    if (not isinstance(ledger, dict) or "verification" not in ledger
            or not set(ledger) <= {"verification", "preparation"} or not isinstance(report, dict)
            or entry.get("version") != "tpe-retry-verification-success-v1" or entry.get("result") != reserved
            or entry.get("dispatch_authorized") is not False or report.get("settlement_performed") is not True
            or report.get("version") != "tpe-retry-verification-cost-v1" or report.get("recovery_authorized") is not False
            or report.get("result_sha256") != hashlib.sha256(_bytes(reserved)).hexdigest()
            or not _seconds(report.get("remaining_seconds")) or not _seconds(report.get("charged_seconds"))
            or report.get("reserved_epochs") != reserved.get("reserved_epochs")):
        raise ValueError("supervised training verification requires its protected success ledger")
    if "preparation" in ledger:
        sealed = ledger["preparation"]
        result = run.get(FIELD)
        cost = sealed.get("report") if isinstance(sealed, dict) else None
        if (not isinstance(result, dict) or result.get("phase") != "prepared" or not isinstance(cost, dict)
                or sealed != _import_entry(result, cost) or cost.get("version") != "tpe-retry-import-cost-v1"
                or cost.get("result_sha256") != hashlib.sha256(_bytes(result)).hexdigest()
                or cost.get("verification_cost_sha256") != hashlib.sha256(_bytes(report)).hexdigest()
                or cost.get("recovery_authorized") is not False or not _seconds(cost.get("charged_seconds"))
                or not _seconds(cost.get("remaining_seconds")) or cost.get("reserved_epochs") != reserved["reserved_epochs"]):
            raise ValueError("frozen verification found an invalid protected import ledger")
    return report


def _capture(repository, request, order, stage, *, _contract=CONTRACT):
    root, _ = _binding(request, order, multi=_contract == MULTI_CONTRACT)
    _paths(root, stage)
    before = repository.get_run_with_order(request.runtime.run_id)
    if _contract not in {CONTRACT, MULTI_CONTRACT}:
        raise ValueError("training preparation supervision contract is unsupported")
    records = capture_delivery_authorities(repository, before, _contract=_contract)
    if len(records) < 2 or before["order"] != order or before["run"].get("status") != "running":
        raise ValueError("training retry preparation requires a running direct retry")
    current, source = records[-1]["run"], records[-2]["run"]
    allowed = set() if stage == "verification" else {FIELD, SUCCESS}
    if any(key.startswith("tpe_") and key not in allowed for key in current):
        raise ValueError("training retry preparation found another consumed stage")
    if stage == "preparation":
        reserved = current.get(FIELD)
        version = "tpe-multi-retry-reservation-v1" if _contract == MULTI_CONTRACT else "tpe-retry-reservation-v1"
        if (not isinstance(reserved, dict) or reserved.get("version") != version
                or reserved.get("phase") != "reserved" or reserved.get("source_run_id") != source["job_id"]
                or reserved.get("child_run_id") != current["job_id"] or reserved.get("recovery_authorized") is not False
                or not isinstance(reserved.get("plan"), dict)
                or not _seconds(reserved.get("charged_seconds")) or not _seconds(reserved.get("remaining_seconds"))
                or reserved["remaining_seconds"] <= 0 or type(reserved.get("reserved_epochs")) is not int
                or reserved["reserved_epochs"] < 0):
            raise ValueError("training import observation requires its unused reserved plan")
        budget = _verification_budget_snapshot(root, current, reserved)
        if _contract == MULTI_CONTRACT and budget is reserved:
            raise ValueError("vector import observation requires its owned verification seal")
        if budget["remaining_seconds"] <= 0:
            raise ValueError("supervised training verification has no remaining budget")
    check_delivery_authorities(repository, records)
    return {"version": "tpe-retry-preparation-baseline-v1", "stage": stage, "authorities": list(records)}


def _stage_binding(request, order, baseline, stage, *, _multi=False):
    root, binding = _binding(request, order, multi=_multi)
    _paths(root, stage)
    if (not isinstance(baseline, dict) or set(baseline) != {"version", "stage", "authorities"}
            or baseline["version"] != "tpe-retry-preparation-baseline-v1" or baseline["stage"] != stage
            or not isinstance(baseline["authorities"], list) or len(baseline["authorities"]) < 2
            or any(not isinstance(item, dict) or not isinstance(item.get("run"), dict)
                   or item.get("order") != order for item in baseline["authorities"])
            or baseline["authorities"][-1]["run"].get("job_id") != request.runtime.run_id):
        raise ValueError("training retry preparation baseline differs from request")
    return root, {**binding, "version": "tpe-retry-preparation-supervision-v1", "stage": stage,
                  "baseline_sha256": hashlib.sha256(_bytes(baseline)).hexdigest()}


class TPERetryPreparationStopRecorder:
    """Single-use trusted owner callbacks; never reopen uncertain starts."""

    _contract = CONTRACT

    def __init__(self, repository, request, order, *, stage):
        self.repository = repository
        self.request, self.order = copy.deepcopy((request, order))
        self.stage = stage
        self.baseline = _capture(repository, self.request, self.order, stage, _contract=self._contract)
        self.root, self.binding = _stage_binding(self.request, self.order, self.baseline, stage,
                                                _multi=self._contract == MULTI_CONTRACT)
        self.armed = self.recorded = False

    def arm(self):
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._arm()

    def _arm(self):
        paths = _paths(self.root, self.stage)
        if (self.armed or self.recorded or any(os.path.lexists(path) for path in paths)
                or os.path.lexists(self.root / "tpe")
                or _capture(self.repository, self.request, self.order, self.stage, _contract=self._contract) != self.baseline
                or _stage_binding(self.request, self.order, self.baseline, self.stage,
                                  _multi=self._contract == MULTI_CONTRACT) != (self.root, self.binding)):
            raise ValueError("training retry preparation requires its unchanged unused start")
        _publish(paths[0], self.baseline)
        _publish(paths[1], self.binding)
        self.armed = True

    def record(self, stopped):
        if not self.armed or self.recorded:
            raise ValueError("training retry preparation stop requires its armed owner")
        stopped = copy.deepcopy(stopped)
        _validate_stop(stopped, binding=self.binding, root=self.root)
        paths = _paths(self.root, self.stage)
        if _decode(_read(paths[0])) != self.baseline or _decode(_read(paths[1])) != self.binding:
            raise ValueError("training retry preparation start changed")
        _publish(paths[2], {"binding": self.binding, "stopped": stopped, "recovery_authorized": False})
        self.recorded = True


class MultiTPERetryPreparationStopRecorder(TPERetryPreparationStopRecorder):
    """Vector verification/import owner; observation never grants execution."""
    _contract = MULTI_CONTRACT


class MultiTPERetryVerificationStopRecorder(MultiTPERetryPreparationStopRecorder):
    """Verification-specific entry point, retaining the same single-use owner."""

    def __init__(self, repository, request, order):
        super().__init__(repository, request, order, stage="verification")


def inspect_multi_retry_verification_stopped(request, order, baseline):
    """Read the vector verification owner's bound stop; not a successful seal."""
    return inspect_retry_preparation_stopped(request, order, baseline, stage="verification", _multi=True)


def inspect_retry_preparation_stopped(request, order, baseline, *, stage, _multi=False):
    """Observe stable request-bound stop evidence; do not settle or dispatch."""
    root, binding = _stage_binding(request, order, baseline, stage, _multi=_multi)
    paths = _paths(root, stage)
    raw = [_read(path) for path in paths]
    receipt = _decode(raw[2])
    if (_decode(raw[0]) != baseline or _decode(raw[1]) != binding or not isinstance(receipt, dict)
            or set(receipt) != {"binding", "stopped", "recovery_authorized"}
            or receipt["binding"] != binding or receipt["recovery_authorized"] is not False):
        raise ValueError("training retry preparation stopped evidence differs from its owner binding")
    _validate_stop(receipt["stopped"], binding=binding, root=root)
    if [_read(path) for path in paths] != raw:
        raise ValueError("training retry preparation evidence changed during inspection")
    return {"version": "tpe-retry-preparation-stop-v1", "stage": stage,
            "source_run_id": baseline["authorities"][-2]["run"]["job_id"], "child_run_id": request.runtime.run_id,
            "baseline_sha256": binding["baseline_sha256"], "receipt_sha256": hashlib.sha256(raw[2]).hexdigest(),
            "tree_exit_status": "observed_empty_owned_job", "exitcode": receipt["stopped"]["tree"]["exitcode"],
            "timed_out": receipt["stopped"]["timed_out"], "elapsed_seconds_upper_bound": receipt["stopped"]["elapsed_seconds"],
            "recovery_authorized": False, "settlement_performed": False}


def _check_verification_successor(root, run, reserved):
    """Validate only the reservation/accounting projection, not imported weights."""
    live = run.get(FIELD)
    if not isinstance(live, dict):
        raise ValueError("verification successor requires a preparation result")
    phase = live.get("phase")
    if phase in {"reserved", "preparing"} and live == {**reserved, "phase": phase}:
        return
    if phase not in {"prepared", "preparation_failed"}:
        raise ValueError("verification successor is not an import terminal state")
    budget = _verification_budget_snapshot(root, run, reserved)
    _check_import_accounting(live, reserved, budget)


def _check_import_accounting(live, reserved, budget):
    phase = live.get("phase")
    if phase not in {"prepared", "preparation_failed"}:
        raise ValueError("import accounting requires a preparation result")
    elapsed = live.get("preparation_elapsed_seconds")
    if not _seconds(elapsed) or (phase == "prepared" and elapsed >= budget["remaining_seconds"]):
        raise ValueError("verification successor has invalid preparation time")
    extra = {"imports", "inherited_journal"} if phase == "prepared" else {"error_type"}
    if (set(live) != set(reserved) | extra | {"preparation_elapsed_seconds"}
            or (phase == "prepared" and (not isinstance(live["imports"], list)
                                         or not isinstance(live["inherited_journal"], dict)))
            or (phase == "preparation_failed" and (not isinstance(live["error_type"], str) or not live["error_type"]))):
        raise ValueError("verification successor has invalid preparation fields")
    expected = {**reserved, "phase": phase, "preparation_elapsed_seconds": elapsed,
                "charged_seconds": budget["charged_seconds"] + elapsed,
                "remaining_seconds": max(0., budget["remaining_seconds"] - elapsed),
                **{key: live[key] for key in extra}}
    if _bytes(live) != _bytes(expected):
        raise ValueError("verification successor changed its reservation or accounting")


def _verification_cost_report(current, plan, stopped, binding, *, _multi=False, _allow_abnormal=False):
    saved_plan, elapsed = current.get("plan"), current.get("verification_elapsed_seconds")
    if ((not _allow_abnormal and (stopped["timed_out"] or stopped["exitcode"] != 0)) or not isinstance(saved_plan, dict)
            or _stable(plan) != _stable(saved_plan) or not _seconds(elapsed)
            or elapsed >= plan["authority"]["remaining_seconds"] or stopped["elapsed_seconds_upper_bound"] < elapsed):
        raise ValueError("verification result or observed time differs from actual numerical plan")
    authority = plan["authority"]
    expected = {"version": "tpe-multi-retry-reservation-v1" if _multi else "tpe-retry-reservation-v1",
                "phase": "reserved", "source_run_id": stopped["source_run_id"],
                "child_run_id": stopped["child_run_id"], "recovery_authorized": False, "plan": saved_plan,
                "verification_elapsed_seconds": elapsed, "charged_seconds": authority["charged_seconds"] + elapsed,
                "remaining_seconds": authority["remaining_seconds"] - elapsed,
                "reserved_epochs": plan["planned_reserved_epochs"]}
    if _bytes(current) != _bytes(expected):
        raise ValueError("verification reservation accounting differs from its source")
    upper = stopped["elapsed_seconds_upper_bound"]
    remaining = max(0., authority["remaining_seconds"] - upper)
    return {"version": "tpe-retry-verification-cost-v1", "source_run_id": stopped["source_run_id"],
            "child_run_id": stopped["child_run_id"], "baseline_sha256": binding["baseline_sha256"],
            "stopped_receipt_sha256": stopped["receipt_sha256"],
            "result_sha256": hashlib.sha256(_bytes(current)).hexdigest(),
            "observed_seconds": elapsed, "supervised_seconds": upper,
            "charged_seconds": authority["charged_seconds"] + upper, "remaining_seconds": remaining,
            "reserved_epochs": plan["planned_reserved_epochs"], "time_budget_exhausted": remaining == 0,
            "recovery_authorized": False, "settlement_performed": False}


def inspect_multi_retry_verification_cost(repository, request, order, baseline, *, cancellation_token=None):
    """Prove vector verification's actual owner time; never approve restoration."""
    return inspect_retry_verification_cost(repository, request, order, baseline,
                                          cancellation_token=cancellation_token, _multi=True)


def inspect_retry_verification_cost(repository, request, order, baseline, *, cancellation_token=None, _frozen=False,
                                    _unstarted=False, _multi=False):
    """Revalidate successful verification and replace its observed elapsed cost.

    This is a read-only proposal: no ledger write, import or recovery permission.
    The original reservation and plan remain byte-for-byte unchanged.
    """
    def check():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_retry_verification_cost")

    check()
    root, binding = _stage_binding(request, order, baseline, "verification", _multi=_multi)
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    if type(_unstarted) is not bool or (_unstarted and _frozen):
        raise ValueError("verification inspection mode invalid")
    closed_status = None
    if _unstarted:
        from dsnnml.service.tpe_delivery_preparation_supervision import _closed_stage_status
        from dsnnml.service.tpe_stage_cancellation import require_import_unstarted

        require_import_unstarted(root, before["run"])
        if before["run"].get("status") in {"failed", "canceled"}:
            closed_status = _closed_stage_status(root, before, status=before["run"]["status"])
    records = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                            _contract=MULTI_CONTRACT if _multi else CONTRACT)
    original = baseline["authorities"]
    live = before["run"].get(FIELD)
    current = live
    if _frozen:
        ledger = before["run"].get(SUCCESS)
        entry = ledger.get("verification") if isinstance(ledger, dict) else None
        current = entry.get("result") if isinstance(entry, dict) else None
        if not isinstance(current, dict):
            raise ValueError("frozen verification requires its protected original result")
        _check_verification_successor(root, before["run"], current)
    expected_run = {**original[-1]["run"], FIELD: live}
    if SUCCESS in before["run"]:
        expected_run[SUCCESS] = before["run"][SUCCESS]
    if SETTLEMENT in before["run"]:
        # This observer proves the original verification, never the later bill.
        expected_run[SETTLEMENT] = before["run"][SETTLEMENT]
    if closed_status is not None:
        expected_run.update({key: before["run"].get(key) for key in ("status", "finished_at", "error")})
    if (before["order"] != order or (closed_status is None and before["run"].get("status") != "running")
            or original[-1]["run"].get("status") != "running" or FIELD in original[-1]["run"]
            or SUCCESS in original[-1]["run"]
            or _bytes(records[:-1]) != _bytes(original[:-1]) or not isinstance(current, dict)
            or _bytes(before["run"]) != _bytes(expected_run)):
        raise ValueError("verification cost authority changed outside its reserved result")
    stopped = inspect_retry_preparation_stopped(request, order, baseline, stage="verification", _multi=_multi)
    if stopped["timed_out"] or stopped["exitcode"] != 0:
        raise ValueError("verification success requires an observed normal worker exit")
    source_id = original[-2]["run"]["job_id"]
    def inspect_plan():
        if _multi:
            return plan_multi_tpe_retry(repository, root.parent, source_id, request.runtime.run_id,
                                       cancellation_token=cancellation_token, _historical=closed_status is not None)
        return plan_tpe_retry(repository, root.parent, source_id, request.runtime.run_id,
                              cancellation_token=cancellation_token, _historical=closed_status is not None)

    plan = inspect_plan()
    report = _verification_cost_report(current, plan, stopped, binding, _multi=_multi)
    check_delivery_authorities(repository, records, cancellation_token=cancellation_token)
    if (inspect_retry_preparation_stopped(request, order, baseline, stage="verification", _multi=_multi) != stopped
            or _stable(inspect_plan()) != _stable(plan)):
        raise ValueError("verification cost evidence changed during inspection")
    check_delivery_authorities(repository, records, cancellation_token=cancellation_token)
    check()
    _bytes(report)
    if SUCCESS in before["run"]:
        _verification_budget_snapshot(root, before["run"], current)
        if _bytes(before["run"][SUCCESS]["verification"]) != _bytes(_verification_entry(current, report)):
            raise ValueError("verification cost differs from its protected success ledger")
    if _unstarted:
        require_import_unstarted(root, before["run"])
        if closed_status is not None and _closed_stage_status(root, before, status=before["run"]["status"]) != closed_status:
            raise ValueError("closed verification lifecycle changed")
    return report


def load_multi_retry_verification_budget(repository, request, order, reserved, *, cancellation_token=None):
    """Require a revalidated owned vector seal, never fall back to worker timing."""
    return load_retry_verification_budget(repository, request, order, reserved,
                                          cancellation_token=cancellation_token, _multi=True)


def load_retry_verification_budget(repository, request, order, reserved, *, cancellation_token=None, _multi=False):
    """Revalidate verification through import terminal state; never approve imports."""
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_retry_verification_budget")
    root, _ = _binding(request, order, multi=_multi)
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    if (not isinstance(before, dict) or before["order"] != order or before["run"].get("status") != "running"):
        raise ValueError("verification budget requires its running authority")
    live = before["run"].get(FIELD)
    _check_verification_successor(root, before["run"], reserved)
    budget = _verification_budget_snapshot(root, before["run"], reserved)
    if budget is reserved:
        if _multi:
            raise ValueError("vector verification budget requires its owned success seal")
        if live.get("phase") not in {"reserved", "preparing"}:
            raise ValueError("frozen verification requires supervised evidence")
        return copy.deepcopy(reserved)
    baseline = _decode(_read(_paths(root, "verification")[0]))
    report = inspect_retry_verification_cost(repository, request, order, baseline,
        cancellation_token=cancellation_token, _frozen=live["phase"] != "reserved", _multi=_multi)
    if (budget != {**report, "settlement_performed": True}
            or repository.get_run_with_order(request.runtime.run_id) != before):
        raise ValueError("verification budget differs from revalidated protected cost")
    return copy.deepcopy(budget)


def _import_evidence(root, order, plan, cancellation_token, *, _multi=False):
    """Read actual imported numerical checkpoints and the complete inherited journal."""
    from dsnnml.service.node_runner import NodeRuntimeResources
    from dsnnml.service.tpe_cnn_evidence import cnn_progress
    from dsnnml.service.tpe_cnn_execution import _with_parameters
    from dsnnml.service.tpe_journal import TPEProposalJournal
    from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order, prepare_tpe_order

    identity = plan["authority"]["identity"]
    snapshot = TPEProposalJournal(root / "tpe/journal", identity).read()
    if snapshot["sha256"] != plan["authority"]["journal_sha256"]:
        raise ValueError("training import journal differs from its stopped source")
    base = (prepare_multi_tpe_order if _multi else prepare_tpe_order)(order, root, root.name)["context"]
    imported = []
    for item in plan["candidates"]:
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_retry_import_evidence")
        number, candidate = item["number"], item["candidate"]
        event = {**snapshot["state"]["history"][number], "kind": "pending", "value": None}
        context = _with_parameters(base, candidate["parameters"])
        context = replace(context, cancellation_token=cancellation_token, execution_fingerprint=candidate["fingerprint"],
            envelope=replace(context.envelope, execution_fingerprint=candidate["fingerprint"]),
            runtime=NodeRuntimeResources.from_local_workspace(root.name, root / f"tpe/trial-{number + 1:03d}",
                device="cpu", metadata={"defer_cnn_checkpoint_cleanup": True}))
        actual = cnn_progress(identity, event, context, root / "tpe", expected=item["checkpoint"])
        if any(_bytes(actual[key]) != _bytes(item[key]) for key in ("checkpoint", "candidate", "progress")):
            raise ValueError("training import numerical evidence differs from its source")
        imported.append({**{key: actual[key] for key in ("checkpoint", "candidate", "progress")},
                         "import_verified": True, "recovery_authorized": False})
    if TPEProposalJournal(root / "tpe/journal", identity).read() != snapshot:
        raise ValueError("training import journal changed during inspection")
    inherited = {"identity": identity, "revision": snapshot["state"]["revision"], "sha256": snapshot["sha256"],
                 "historical_reserved_epochs": snapshot["state"]["epoch_budget"]["reserved"],
                 "recovery_authorized": False}
    return imported, inherited


def _import_cost_report(current, budget, stopped, binding, *, _allow_abnormal=False):
    if ((not _allow_abnormal and (stopped["timed_out"] or stopped["exitcode"] != 0))
            or stopped["elapsed_seconds_upper_bound"] < current["preparation_elapsed_seconds"]):
        raise ValueError("training import success requires a normal stopped worker covering its elapsed time")
    upper = stopped["elapsed_seconds_upper_bound"]
    remaining = max(0., budget["remaining_seconds"] - upper)
    return {"version": "tpe-retry-import-cost-v1", "source_run_id": stopped["source_run_id"],
            "child_run_id": stopped["child_run_id"], "baseline_sha256": binding["baseline_sha256"],
            "stopped_receipt_sha256": stopped["receipt_sha256"],
            "result_sha256": hashlib.sha256(_bytes(current)).hexdigest(),
            "verification_cost_sha256": hashlib.sha256(_bytes(budget)).hexdigest(),
            "observed_seconds": current["preparation_elapsed_seconds"], "supervised_seconds": upper,
            "charged_seconds": budget["charged_seconds"] + upper, "remaining_seconds": remaining,
            "reserved_epochs": current["reserved_epochs"], "time_budget_exhausted": remaining == 0,
            "recovery_authorized": False, "settlement_performed": False}


def inspect_multi_retry_import_cost(repository, request, order, baseline, *, cancellation_token=None):
    """Prove vector import numerics and supervised cost without granting execution."""
    return inspect_retry_import_cost(repository, request, order, baseline,
                                      cancellation_token=cancellation_token, _multi=True)


def inspect_retry_import_cost(repository, request, order, baseline, *, cancellation_token=None, _multi=False):
    """Prove stopped import numerics and propose its cost; no write or dispatch."""
    def check():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_retry_import_cost")

    check()
    root, binding = _stage_binding(request, order, baseline, "preparation", _multi=_multi)
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    records = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                            _contract=MULTI_CONTRACT if _multi else CONTRACT)
    original = baseline["authorities"]
    initial = original[-1]["run"]
    current = before["run"].get(FIELD)
    reserved = initial.get(FIELD)
    ledger = before["run"].get(SUCCESS)
    if (before["order"] != order or before["run"].get("status") != "running"
            or initial.get("status") != "running" or not isinstance(current, dict)
            or current.get("phase") != "prepared" or not isinstance(reserved, dict)
            or reserved.get("phase") != "reserved" or not isinstance(ledger, dict)
            or initial.get(SUCCESS) != {"verification": ledger.get("verification")}
            or any(key.startswith("tpe_") and key not in {FIELD, SUCCESS} for key in initial)
            or _bytes(records[:-1]) != _bytes(original[:-1])
            or _bytes(before["run"]) != _bytes({**initial, FIELD: current, SUCCESS: ledger})):
        raise ValueError("training import authority differs from its supervised baseline")
    budget_loader = load_multi_retry_verification_budget if _multi else load_retry_verification_budget
    planner = plan_multi_tpe_retry if _multi else plan_tpe_retry
    budget = budget_loader(repository, request, order, reserved, cancellation_token=cancellation_token)
    stopped = inspect_retry_preparation_stopped(request, order, baseline, stage="preparation", _multi=_multi)
    report = _import_cost_report(current, budget, stopped, binding)
    plan = planner(repository, root.parent, original[-2]["run"]["job_id"], root.name,
                          cancellation_token=cancellation_token)
    if _stable(plan) != _stable(reserved["plan"]):
        raise ValueError("training import plan differs from its original reservation")
    def evidence():
        if _multi:
            return _import_evidence(root, order, plan, cancellation_token, _multi=True)
        return _import_evidence(root, order, plan, cancellation_token)

    imports, inherited = evidence()
    if _bytes(current["imports"]) != _bytes(imports) or _bytes(current["inherited_journal"]) != _bytes(inherited):
        raise ValueError("training import result differs from actual numerical evidence")
    check_delivery_authorities(repository, records, cancellation_token=cancellation_token)
    if (budget_loader(repository, request, order, reserved, cancellation_token=cancellation_token) != budget
            or inspect_retry_preparation_stopped(request, order, baseline, stage="preparation", _multi=_multi) != stopped
            or evidence() != (imports, inherited)):
        raise ValueError("training import evidence changed during cost inspection")
    check_delivery_authorities(repository, records, cancellation_token=cancellation_token)
    check()
    _bytes(report)
    if "preparation" in ledger and _bytes(ledger["preparation"]) != _bytes(_import_entry(current, report)):
        raise ValueError("training import cost differs from its protected success ledger")
    return report


def seal_multi_retry_import_success(repository, request, order, baseline, *, cancellation_token=None):
    """Pin a vector import's revalidated owner bill, without execution admission."""
    return seal_retry_import_success(repository, request, order, baseline,
                                     cancellation_token=cancellation_token, _multi=True)


def seal_retry_import_success(repository, request, order, baseline, *, cancellation_token=None, _multi=False):
    """Commit revalidated import cost once; neither consume nor authorize execution."""
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    records = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                            _contract=MULTI_CONTRACT if _multi else CONTRACT)
    inspector = inspect_multi_retry_import_cost if _multi else inspect_retry_import_cost
    report = inspector(repository, request, order, baseline, cancellation_token=cancellation_token)
    entry = _import_entry(before["run"][FIELD], report)
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_retry_import_seal")
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, records)
        ledger = before["run"][SUCCESS]
        if "preparation" in ledger:
            if _bytes(ledger["preparation"]) != _bytes(entry):
                raise ValueError("training import success conflicts with committed ledger")
            return copy.deepcopy(entry), True
        repository._upsert_run(connection, {**before["run"], SUCCESS: {**ledger, "preparation": entry}})
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_retry_import_before_commit")
    return copy.deepcopy(entry), False


def _execution_prepared_snapshot(root, run, prepared):
    """Select exact execution costs; structural only, never a numerical permit."""
    if SUCCESS not in run and not any(os.path.lexists(path) for stage in ("verification", "preparation")
                                      for path in _paths(root, stage)):
        return prepared
    ledger = run.get(SUCCESS)
    entry = ledger.get("preparation") if isinstance(ledger, dict) else None
    report = entry.get("report") if isinstance(entry, dict) else None
    verification = ledger.get("verification") if isinstance(ledger, dict) else None
    prior = verification.get("report") if isinstance(verification, dict) else None
    if (not isinstance(ledger, dict) or set(ledger) != {"verification", "preparation"}
            or not isinstance(report, dict) or not isinstance(prior, dict)
            or not isinstance(prepared, dict) or prepared.get("phase") != "prepared"
            or entry != _import_entry(prepared, report)
            or report.get("version") != "tpe-retry-import-cost-v1" or report.get("recovery_authorized") is not False
            or report.get("result_sha256") != hashlib.sha256(_bytes(prepared)).hexdigest()
            or report.get("verification_cost_sha256") != hashlib.sha256(_bytes(prior)).hexdigest()
            or not all(_seconds(report.get(key)) for key in ("charged_seconds", "remaining_seconds"))
            or report.get("reserved_epochs") != prepared.get("reserved_epochs")):
        raise ValueError("training execution requires its protected import success ledger")
    return {**copy.deepcopy(prepared), "charged_seconds": report["charged_seconds"],
            "remaining_seconds": report["remaining_seconds"]}


def load_multi_retry_execution_prepared(repository, request, order, *, cancellation_token=None):
    """Revalidate vector imports and supervised costs without granting execution."""
    return load_retry_execution_prepared(repository, request, order,
                                          cancellation_token=cancellation_token, _multi=True)


def load_retry_execution_prepared(repository, request, order, *, cancellation_token=None, _multi=False):
    """Revalidate live imported numerics and derive execution costs without writes."""
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_retry_execution_budget")
    root, _ = _binding(request, order, multi=_multi)
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    prepared = before["run"].get(FIELD) if isinstance(before, dict) else None
    if (not isinstance(prepared, dict) or prepared.get("phase") != "prepared"
            or before["order"] != order or before["run"].get("status") != "running"):
        raise ValueError("execution budget requires its unused prepared authority")
    result = _execution_prepared_snapshot(root, before["run"], prepared)
    if _multi and result is prepared:
        raise ValueError("vector execution budget requires its owned import seal")
    if result is not prepared:
        baseline = _decode(_read(_paths(root, "preparation")[0]))
        inspector = inspect_multi_retry_import_cost if _multi else inspect_retry_import_cost
        report = inspector(repository, request, order, baseline, cancellation_token=cancellation_token)
        if before["run"][SUCCESS]["preparation"] != _import_entry(prepared, report):
            raise ValueError("training execution budget differs from revalidated import cost")
    if (repository.get_run_with_order(request.runtime.run_id) != before
            or _execution_prepared_snapshot(root, before["run"], prepared) != result):
        raise ValueError("training execution budget changed during inspection")
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_retry_execution_budget_complete")
    return copy.deepcopy(result)


def _historical_import_evidence(root, plan, prepared, cancellation_token):
    """Validate inherited prefix and source-proven original imports, not current weights."""
    from dsnnml.service.tpe_journal import TPEProposalJournal

    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_retry_import_history_prefix")
    identity = plan["authority"]["identity"]
    inherited = prepared.get("inherited_journal")
    revision = inherited.get("revision") if isinstance(inherited, dict) else None
    if type(revision) is not int or revision < 0:
        raise ValueError("import history requires its original journal revision")
    journal = TPEProposalJournal(root / "tpe/journal", identity)
    snapshot = journal.read()
    if revision > snapshot["state"]["revision"]:
        raise ValueError("import history is ahead of the current journal")
    path = journal.directory / f"{revision:04d}.json"
    raw = _read(path)
    prefix = _decode(raw)
    if (hashlib.sha256(raw).hexdigest() != plan["authority"]["journal_sha256"]
            or prefix["identity"] != identity or prefix["revision"] != revision):
        raise ValueError("import history lost its source-pinned journal prefix")
    expected = {"identity": identity, "revision": revision, "sha256": hashlib.sha256(raw).hexdigest(),
                "historical_reserved_epochs": prefix["epoch_budget"]["reserved"], "recovery_authorized": False}
    imports = [{**{key: item[key] for key in ("checkpoint", "candidate", "progress")},
                "import_verified": True, "recovery_authorized": False} for item in plan["candidates"]]
    if _bytes(inherited) != _bytes(expected) or _bytes(prepared.get("imports")) != _bytes(imports):
        raise ValueError("protected import history differs from the revalidated source")
    if _read(path) != raw or journal.read() != snapshot:
        raise ValueError("import history journal changed during inspection")
    return snapshot["sha256"]


def inspect_multi_retry_preparation_history(repository, request, order, *, cancellation_token=None):
    """Revalidate vector preparation after execution; no lifecycle/dispatch grant."""
    return inspect_retry_preparation_history(repository, request, order,
                                             cancellation_token=cancellation_token, _multi=True)


def inspect_retry_preparation_history(repository, request, order, *, cancellation_token=None, _unstarted=False, _multi=False):
    """Revalidate sealed preparation after execution starts, never current model success.

    Uses actual lifecycle authority and immutable source numerics, not a
    fabricated prepared repository or the target's advanced training checkpoint.
    """
    from dsnnml.service.tpe_completion import (
        _final_run,
        inspect_completion_binding,
        inspect_multi_completion_binding,
    )
    from dsnnml.service.tpe_delivery_preparation_supervision import _closed_stage_status
    from dsnnml.service.tpe_retry_supervision import (
        inspect_multi_retry_stopped,
        inspect_retry_stopped,
        load_multi_retry_prepared,
        load_retry_prepared,
    )

    root, _ = _binding(request, order, multi=_multi)
    load_prepared = load_multi_retry_prepared if _multi else load_retry_prepared
    inspect_stopped = inspect_multi_retry_stopped if _multi else inspect_retry_stopped
    completion_binding = inspect_multi_completion_binding if _multi else inspect_completion_binding
    if type(_unstarted) is not bool:
        raise ValueError("preparation history mode must be boolean")

    def closed_status(record, authorities):
        if (not _multi and record["run"].get("status") == "failed"
                and os.path.lexists(root / "tpe-postexport-failure-completion")):
            from dsnnml.service.linux_tpe_postexport import inspect_postexport_closure

            # The database close may precede its status replica. Bind only its
            # actual committed snapshot and pinned old status, never synthesize
            # a running view. All import, ancestor and cost checks still follow.
            inspect_postexport_closure(root, record, authorities, _pending_replica=True)
            raw = _read(root / "tpe-postexport-failure-completion/run.json")
            if raw != _bytes(record["run"]):
                raise ValueError("postexport preparation snapshot changed")
            return raw
        return _closed_stage_status(root, record, status=record["run"]["status"])

    def observe():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_retry_preparation_history")
        before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
        records = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                                _contract=MULTI_CONTRACT if _multi else CONTRACT)
        run = before["run"]
        closed = (closed_status(before, records)
                  if run.get("status") in {"failed", "canceled"} else None)
        completed = (completion_binding(repository, root.parent, root.name, cancellation_token=cancellation_token)
                     if run.get("status") == "succeeded" else None)
        ledger = run.get(SUCCESS)
        current = run.get(FIELD)
        if (before["order"] != order or run.get("status") not in {"running", "failed", "canceled", "succeeded"} or not isinstance(current, dict)
                or current.get("phase") not in {"prepared", "executing", "trials_completed", "failed", "canceled"}
                or not isinstance(ledger, dict) or set(ledger) != {"verification", "preparation"}
                or any(not isinstance(ledger[key], dict) for key in ledger)):
            raise ValueError("preparation history requires actual execution and both protected seals")
        reserved = ledger["verification"].get("result")
        prepared = ledger["preparation"].get("result")
        if not isinstance(reserved, dict) or not isinstance(prepared, dict):
            raise ValueError("preparation history lacks original results")
        effective = _execution_prepared_snapshot(root, run, prepared)
        if _unstarted:
            from dsnnml.service.tpe_stage_cancellation import require_training_unstarted

            require_training_unstarted(root, run)
            if _bytes(current) != _bytes(prepared):
                raise ValueError("unstarted preparation differs from its protected import result")
        elif effective != load_prepared(repository, request, order):
            raise ValueError("preparation history differs from the saved execution budget")
        preclaim_stop = None
        if current["phase"] == "prepared" and not _unstarted:
            if any(os.path.lexists(root / "tpe" / name) for name in ("retry-start.json", "retry-terminal.json")):
                raise ValueError("unclaimed preparation history has execution artifacts")
            preclaim_stop = inspect_stopped(request, order, effective)
        baselines, bindings, stops = {}, {}, {}
        for stage in ("verification", "preparation"):
            baselines[stage] = _decode(_read(_paths(root, stage)[0]))
            _, bindings[stage] = _stage_binding(request, order, baselines[stage], stage, _multi=_multi)
            stops[stage] = inspect_retry_preparation_stopped(request, order, baselines[stage], stage=stage, _multi=_multi)
            if _bytes(baselines[stage]["authorities"][:-1]) != _bytes(records[:-1]):
                raise ValueError("preparation history ancestor authority changed")
        initial = baselines["verification"]["authorities"][-1]["run"]
        import_initial = baselines["preparation"]["authorities"][-1]["run"]
        expected = {**initial, FIELD: current, SUCCESS: ledger}
        # A later execution bill is checked by its own inspector, not approved here.
        if "tpe_supervised_settlement" in run:
            expected["tpe_supervised_settlement"] = run["tpe_supervised_settlement"]
        # Later delivery stages do not rewrite training preparation. Their own
        # inspectors prove delivery; recognizing these fields approves none of it.
        delivery_fields = ("tpe_delivery_reservation", "tpe_selection_settlement", "tpe_export_settlement",
                           "tpe_publication", "tpe_publication_settlement")
        if "tpe_selection_settlement" in run:
            # Recognize only scalar interrupted/canceled/returned-failure/selected windows. Their own
            # inspectors prove original stop, prefix and cost; this preparation
            # reader must neither recurse into them nor authorize a later bill.
            claim = {"version": "tpe-delivery-reservation-v1", "phase": "verifying",
                     "run_id": root.name, "delivery_authorized": False}
            selection_bill = run["tpe_selection_settlement"]
            selection = run.get("tpe_delivery_reservation")
            selection_completed = (isinstance(selection_bill, dict) and selection_bill.get("phase") == "selected")
            if selection_completed:
                valid_window = (run.get("status") in {"running", "succeeded", "failed", "canceled"}
                                and isinstance(selection, dict)
                                and selection.get("phase") in {"reserved", "executing", "exported", "failed", "canceled"})
            elif isinstance(selection_bill, dict) and selection_bill.get("phase") == "failed":
                # Recognition only: the outer selection inspector rechecks the
                # original response, recorded worker failure and stopped cost.
                valid_window = (run.get("status") in {"running", "failed"} and type(selection) is dict
                    and set(selection) == set(claim) | {"verification_elapsed_seconds", "error_type"}
                    and selection == {**claim, "phase": "verification_failed",
                                      "verification_elapsed_seconds": selection.get("verification_elapsed_seconds"),
                                      "error_type": selection.get("error_type")}
                    and _seconds(selection.get("verification_elapsed_seconds"))
                    and type(selection.get("error_type")) is str and selection["error_type"].isidentifier()
                    and len(selection["error_type"]) <= 200 and selection["error_type"] != "CancellationRequested")
            elif isinstance(selection_bill, dict) and selection_bill.get("phase") == "canceled":
                # Structural recognition only. The selection inspector must
                # reprove the original cancellation, guardian stop and cost.
                valid_window = run.get("status") in {"running", "canceled"} and selection == claim
            else:
                valid_window = (isinstance(selection_bill, dict) and selection_bill.get("phase") == "interrupted"
                                and run.get("status") in {"running", "failed"} and selection == claim)
            if _multi or not valid_window:
                raise ValueError("selection bill is outside its qualified preparation lifecycle")
            if run["status"] in {"failed", "canceled"}:
                from dsnnml.service.tpe_selection_supervision import (
                    _closed_entry,
                    inspect_selection_delivery_closure,
                )

                reader = inspect_selection_delivery_closure if selection_completed else _closed_entry
                binding = reader(root, before, records)  # Lifecycle binding only, never later cost approval.
                if selection_completed and "tpe_finalization" in run:
                    # Only the exact original finalization closure can add this
                    # later field. Numerical publication/cost reproof stays with
                    # its caller; this never grants a new training opportunity.
                    expected["tpe_finalization"] = binding["before_run"]["tpe_finalization"]
        if any(key in run for key in delivery_fields):
            bill = run.get("tpe_supervised_settlement")
            if (current.get("phase") != "trials_completed" or not isinstance(bill, dict)
                    or bill.get("phase") != "trials_completed" or bill.get("settlement_performed") is not True
                    or bill.get("recovery_authorized") is not False or bill.get("child_run_id") != root.name
                    or bill.get("source_run_id") != run.get("source_job_id")
                    or bill.get("prepared_sha256") != hashlib.sha256(_bytes(effective)).hexdigest()):
                raise ValueError("delivery history requires its bound completed training bill")
            expected.update({key: run[key] for key in delivery_fields if key in run})
        if closed is not None:
            bill = run.get("tpe_supervised_settlement")
            if run["status"] == "canceled" and not _unstarted:
                export_bill = run.get("tpe_export_settlement")
                publication, publication_bill = run.get("tpe_publication"), run.get("tpe_publication_settlement")
                publication_canceled = (isinstance(publication, dict) and publication.get("phase") in {"canceled", "published"}
                    and isinstance(publication_bill, dict) and publication_bill.get("phase") == publication["phase"]
                    and publication_bill.get("settlement_performed") is True)
                before_publication = (isinstance(export_bill, dict) and export_bill.get("phase") == "exported"
                    and not any(key in run for key in ("tpe_publication", "tpe_publication_settlement")))
                if before_publication:
                    from dsnnml.service.tpe_stage_cancellation import require_publication_unstarted

                    require_publication_unstarted(root, run)
                export_phase = "exported" if publication_canceled or before_publication else "canceled"
                training_canceled = (current.get("phase") == "canceled"
                    and isinstance(bill, dict) and bill.get("phase") == "canceled")
                export_canceled = (current.get("phase") == "trials_completed"
                    and isinstance(export_bill, dict) and export_bill.get("phase") == export_phase
                    and export_bill.get("settlement_performed") is True
                    and run.get("tpe_delivery_reservation", {}).get("phase") == export_phase
                    and (publication_canceled or not any(key in run for key in ("tpe_publication", "tpe_publication_settlement"))))
                # The selected-delivery closure above binds this canceled Run
                # to its original executing claim and commit-uncertain bill.
                # Recognize that lifecycle without changing the bill to canceled;
                # the outer export reader still proves the sealed terminal,
                # original guardian stop and complete cumulative accounting.
                uncommitted_export_canceled = (not _multi and current.get("phase") == "trials_completed"
                    and isinstance(run.get("tpe_selection_settlement"), dict)
                    and run["tpe_selection_settlement"].get("phase") == "selected"
                    and isinstance(export_bill, dict) and export_bill.get("phase") == "commit_uncertain"
                    and export_bill.get("terminal_phase") == "canceled"
                    and export_bill.get("settlement_performed") is True
                    and run.get("tpe_delivery_reservation", {}).get("phase") == "executing"
                    and not any(key in run for key in ("tpe_publication", "tpe_publication_settlement")))
                # The export inspector proves its terminal, owner and budget.
                # This history check only recognizes the later canceled stage.
                before_export = (current.get("phase") == "trials_completed"
                    and "tpe_export_settlement" not in run and isinstance(bill, dict)
                    and bill.get("phase") == "trials_completed")
                if before_export:
                    from dsnnml.service.tpe_stage_cancellation import require_export_unstarted

                    selection_canceled = (isinstance(run.get("tpe_selection_settlement"), dict)
                                          and run["tpe_selection_settlement"].get("phase") == "canceled")
                    # The exact verifying claim and canceled closure were
                    # bound above. It is not an executable export reservation.
                    guarded = ({key: value for key, value in run.items() if key != "tpe_delivery_reservation"}
                               if selection_canceled else run)
                    require_export_unstarted(root, guarded)
                if not training_canceled and not export_canceled and not uncommitted_export_canceled and not before_export:
                    raise ValueError("canceled preparation history requires canceled execution evidence")
            if not _unstarted and (not isinstance(bill, dict) or bill.get("settlement_performed") is not True
                    or bill.get("recovery_authorized") is not False
                    or bill.get("prepared_sha256") != hashlib.sha256(_bytes(effective)).hexdigest()):
                raise ValueError("closed preparation history requires its protected execution bill")
            expected.update({key: run.get(key) for key in ("status", "finished_at", "error")})
        if completed is not None:
            if current.get("phase") != "trials_completed" or _bytes(completed["before_run"]) != _bytes(expected):
                raise ValueError("completed preparation history differs from its running predecessor")
            expected = _final_run(completed)
        if (initial.get("status") != "running" or any(key.startswith("tpe_") for key in initial)
                or _bytes(run) != _bytes(expected)
                or _bytes(import_initial) != _bytes({**initial, FIELD: reserved,
                    SUCCESS: {"verification": ledger["verification"]}})):
            raise ValueError("preparation history lifecycle changed outside execution")
        if _multi:
            plan = plan_multi_tpe_retry(repository, root.parent, records[-2]["run"]["job_id"], root.name,
                                       cancellation_token=cancellation_token, _historical=closed is not None or completed is not None)
        else:
            plan = plan_tpe_retry(repository, root.parent, records[-2]["run"]["job_id"], root.name,
                                  cancellation_token=cancellation_token, _historical=closed is not None or completed is not None)
        verification = _verification_cost_report(reserved, plan, stops["verification"], bindings["verification"], _multi=_multi)
        if ledger["verification"] != _verification_entry(reserved, verification):
            raise ValueError("historical verification differs from its protected cost")
        budget = {**verification, "settlement_performed": True}
        _check_import_accounting(prepared, reserved, budget)
        journal_sha256 = _historical_import_evidence(root, plan, prepared, cancellation_token)
        if _unstarted:
            imports, inherited = _import_evidence(root, order, plan, cancellation_token, _multi=_multi)
            if _bytes(prepared["imports"]) != _bytes(imports) or _bytes(prepared["inherited_journal"]) != _bytes(inherited):
                raise ValueError("unstarted training import differs from actual checkpoint evidence")
            require_training_unstarted(root, run)
        imported = _import_cost_report(prepared, budget, stops["preparation"], bindings["preparation"])
        if ledger["preparation"] != _import_entry(prepared, imported):
            raise ValueError("historical import differs from its protected cost")
        check_delivery_authorities(repository, records, cancellation_token=cancellation_token)
        if closed is not None and closed_status(before, records) != closed:
            raise ValueError("closed preparation lifecycle replica changed")
        if completed is not None and completion_binding(repository, root.parent, root.name,
                cancellation_token=cancellation_token) != completed:
            raise ValueError("completed preparation lifecycle binding changed")
        if preclaim_stop is not None and (inspect_stopped(request, order, effective) != preclaim_stop
                or any(os.path.lexists(root / "tpe" / name) for name in ("retry-start.json", "retry-terminal.json"))):
            raise ValueError("unclaimed preparation stopped evidence changed")
        return {"record": before, "plan": _stable(plan), "effective": effective,
                "verification": verification, "preparation": imported, "journal_sha256": journal_sha256,
                "closed_status": closed, "completion": completed, "preclaim_stop": preclaim_stop}

    evidence = observe()
    if observe() != evidence:
        raise ValueError("preparation history changed during inspection")
    return {"version": "tpe-retry-preparation-history-v1", "source_run_id": evidence["effective"]["source_run_id"],
            "child_run_id": root.name, "verification": evidence["verification"], "preparation": evidence["preparation"],
            "execution_prepared_sha256": hashlib.sha256(_bytes(evidence["effective"])).hexdigest(),
            "current_journal_sha256": evidence["journal_sha256"], "current_model_verified": _unstarted,
            "execution_claimed": not _unstarted and evidence["preclaim_stop"] is None,
            "recovery_authorized": False, "settlement_performed": False}


def seal_multi_retry_verification_success(repository, request, order, baseline, *, cancellation_token=None):
    """Protect the vector owner's verified bill; not import or dispatch admission."""
    return seal_retry_verification_success(repository, request, order, baseline,
                                           cancellation_token=cancellation_token, _multi=True)


def seal_retry_verification_success(repository, request, order, baseline, *, cancellation_token=None, _multi=False):
    """Revalidate and commit the owner's verification cost once; no dispatch."""
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    records = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                            _contract=MULTI_CONTRACT if _multi else CONTRACT)
    inspector = inspect_multi_retry_verification_cost if _multi else inspect_retry_verification_cost
    report = inspector(repository, request, order, baseline, cancellation_token=cancellation_token)
    entry = _verification_entry(before["run"][FIELD], report)
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_retry_verification_seal")
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, records)
        existing = before["run"].get(SUCCESS)
        if existing is not None:
            if _bytes(existing) != _bytes({"verification": entry}):
                raise ValueError("verification success conflicts with committed ledger")
            return copy.deepcopy(entry), True
        repository._upsert_run(connection, {**before["run"], SUCCESS: {"verification": entry}})
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_retry_verification_before_commit")
    return copy.deepcopy(entry), False
