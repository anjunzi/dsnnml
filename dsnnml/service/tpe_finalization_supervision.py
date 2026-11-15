"""Original Linux stop for selected/recovered finalization, before and after commit.

Private stop observation and interrupted cost settlement; no retry grant.
The existing lifecycle is not switched to this stage until all windows qualify.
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
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import CONTRACT
from dsnnml.service.tpe_supervision import _binding, _validate_stop


def _digest(value):
    return hashlib.sha256(_bytes(value)).hexdigest()


def _paths(root):
    return tuple(root / ("tpe-finalization-" + name + ".json") for name in ("baseline", "start", "exit"))


def _receipt_shape(value):
    keys = {"binding", "stopped", "recovery_authorized", "run_success_authorized"}
    return type(value) is dict and set(value) in (
        keys, keys | {"worker_finalization"}, keys | {"cancellation_request"},
        keys | {"worker_finalization", "cancellation_request"})


def _original_cancellation(root, order, source):
    from dsnnml.service.tpe_cancellation import _binding as cancel_binding
    from dsnnml.service.tpe_cancellation import _load

    path, binding = cancel_binding(root.parent, {"order": order, "run": source})
    if path != root:
        raise ValueError("finalization cancellation workspace changed")
    value = _load(root / "cancel-request.json", binding)
    if _read(root / "cancel-request.json") != _bytes(value):
        raise ValueError("finalization cancellation request is not canonical")
    return value


def _receipt_cancellation(root, order, source, receipt):
    worker = receipt.get("worker_finalization")
    if type(worker) is dict and worker.get("phase") == "canceled":
        _worker_failure(root, source, {**source, "tpe_finalization": worker})
    elif "worker_finalization" not in receipt and "cancellation_request" in receipt:
        _forced_cancellation_stop(root, receipt["stopped"])
    else:
        if "cancellation_request" in receipt or os.path.lexists(root / "cancel-request.json"):
            raise ValueError("finalization failed stop cannot consume cancellation")
        return None
    value = _original_cancellation(root, order, source)
    if _bytes(value) != _bytes(receipt.get("cancellation_request")):
        raise ValueError("finalization canceled stop lost its original request")
    return value


def _forced_cancellation_stop(root, stopped):
    """Only an actual owner-cancelled unreturned process, never a deadline/crash."""
    stage = root / ".linux-tpe-stages" / stopped["linux"]["binding_sha256"]
    raw = _decode(_read(stage / "stopped.json"))
    if (raw["reason"] != "owner_cancel" or stopped["tree"]["exitcode"] == 0 or stopped["timed_out"]
            or raw["response_sha256"] is not None or os.path.lexists(stage / "response.json")):
        raise ValueError("forced finalization cancellation lacks an original unreturned owner stop")


def _worker_failure(root, source, run):
    """Validate original failed/canceled worker accounting, not its stopped cost."""
    from dsnnml.service.tpe_completion import _finalization_cost, _partial_finalization_files

    cost = run.get("tpe_finalization")
    if (type(cost) is not dict or cost.get("phase") not in {"failed", "canceled"}
            or not _seconds(cost.get("elapsed_seconds"))
            or type(cost.get("error_type")) is not str or not cost["error_type"].isidentifier()
            or len(cost["error_type"]) > 200
            or (cost["error_type"] == "CancellationRequested") != (cost["phase"] == "canceled")
            or type(cost.get("files_may_exist")) is not bool):
        raise ValueError("finalization worker failure has invalid accounting")
    expected = _finalization_cost(root.name, source, cost["phase"], cost["elapsed_seconds"])
    expected.update(error_type=cost["error_type"], files_may_exist=os.path.lexists(root / "tpe-completion"),
                    partial_files=_partial_finalization_files(root))
    if (_bytes(cost) != _bytes(expected) or not _seconds(cost["charged_seconds"])
            or _bytes(run) != _bytes({**source, "tpe_finalization": expected})):
        raise ValueError("finalization worker failure differs from original source or files")
    return cost


def _returned_failure_response(root, binding, stopped, worker_cost, cancellation_request=None):
    """Bind a returned failure or cooperative cancellation, never infer a crash."""
    from dsnnml.service.node_runner import NodeExecutionRequest

    stage = root / ".linux-tpe-stages" / stopped["linux"]["binding_sha256"]
    request_raw = _read(stage / "request.json")
    request = NodeExecutionRequest.from_json(request_raw.decode("utf-8"))
    envelope = request.envelope
    prefix = (f"NodeExecutionError: node execution failed [stage={envelope.stage_id}, "
              f"node={envelope.node_id}, component={envelope.component}]: {worker_cost['error_type']}: ")
    raw_stop = _decode(_read(stage / "stopped.json"))
    raw = _read(stage / "response.json")
    response = _decode(raw)
    canceled = worker_cost["phase"] == "canceled"
    keys = {"schema_version", "request_id", "status"} | ({"reason", "safe_point"} if canceled else {"error"})
    if (hashlib.sha256(request_raw).hexdigest() != binding["request_sha256"]
            or raw_stop["reason"] != "completed" or stopped["tree"]["exitcode"] != 0 or stopped["timed_out"]
            or stopped["elapsed_seconds"] < worker_cost["elapsed_seconds"]
            or hashlib.sha256(raw).hexdigest() != raw_stop["response_sha256"]
            or type(response) is not dict or set(response) != keys
            or response["schema_version"] != "1.0" or response["request_id"] != binding["request_id"]
            or response["status"] != ("canceled" if canceled else "failed")):
        raise ValueError("finalization failed response differs from original worker accounting")
    if canceled:
        if (type(cancellation_request) is not dict or response["reason"] != cancellation_request["reason"]
                or type(response["safe_point"]) is not str or not response["safe_point"]
                or len(response["safe_point"]) > 200):
            raise ValueError("finalization canceled response differs from original request")
    elif (cancellation_request is not None or type(response["error"]) is not str
            or not response["error"].startswith(prefix)):
        raise ValueError("finalization failed response differs from original error")


def _stage_names(run):
    """Bind one execution kind; recovered delivery must not invent training/selection."""
    if "tpe_delivery_recovery" in run:
        recovery, exported = run["tpe_delivery_recovery"], run.get("tpe_recovery_export_settlement")
        source = run.get("source_job_id")
        if (type(source) is not str or not source or source == run.get("job_id")
                or type(run.get("attempt")) is not int or run["attempt"] < 2
                or any(key in run for key in ("tpe_selection_settlement", "tpe_delivery_reservation",
                    "tpe_recovery_reservation", "tpe_supervised_settlement", "tpe_export_settlement"))
                or type(recovery) is not dict or recovery.get("version") != "tpe-delivery-recovery-terminal-v1"
                or recovery.get("phase") != "exported" or recovery.get("source_run_id") != source
                or recovery.get("child_run_id") != run.get("job_id")
                or type(exported) is not dict or exported.get("version") != "tpe-recovery-export-settlement-v1"
                or exported.get("phase") != "exported" or exported.get("settlement_performed") is not True
                or exported.get("source_run_id") != source or exported.get("child_run_id") != run.get("job_id")):
            raise ValueError("finalization requires one bound completed delivery recovery")
        return ("tpe-delivery-verification-exit.json", "tpe-delivery-preparation-exit.json",
                "tpe-recovery-export-exit.json", "tpe-publication-supervised-exit.json")
    selection = run.get("tpe_selection_settlement")
    if (type(selection) is not dict or selection.get("phase") != "selected"
            or selection.get("settlement_performed") is not True or "tpe_recovery_export_settlement" in run):
        raise ValueError("finalization requires its original supervised selection")
    names = (("tpe-supervised-exit.json",) if run["attempt"] == 1 else
             ("tpe-retry-verification-exit.json", "tpe-retry-preparation-exit.json", "tpe-retry-supervised-exit.json"))
    return names + ("tpe-selection-exit.json", "tpe-export-supervised-exit.json", "tpe-publication-supervised-exit.json")


def _bound(request, order, baseline):
    root, binding = _binding(request, order)
    if (not sys.platform.startswith("linux") or type(baseline) is not dict
            or set(baseline) != {"version", "run_id", "authorities"}
            or baseline["version"] != "tpe-finalization-baseline-v1" or baseline["run_id"] != root.name
            or type(baseline["authorities"]) is not list or not baseline["authorities"]):
        raise ValueError("finalization supervision requires its original Linux scalar baseline")
    before = baseline["authorities"][-1]
    if (type(before) is not dict or set(before) != {"order", "run"}
            or type(before["run"]) is not dict):
        raise ValueError("finalization baseline has no original Run authority")
    run = before["run"]
    bill = run.get("tpe_publication_settlement")
    if (before.get("order") != order or run.get("job_id") != root.name or run.get("status") != "running"
            or run.get("device") != "cpu" or run.get("internal_execution_contract") != CONTRACT
            or any(key in run for key in ("tpe_completion", "tpe_finalization"))
            or not isinstance(bill, dict) or bill.get("version") != "tpe-publication-settlement-v1"
            or bill.get("phase") != "published" or bill.get("settlement_performed") is not True
            or bill.get("run_success_authorized") is not False
            or not _seconds(bill.get("charged_seconds")) or not _seconds(bill.get("remaining_seconds"))
            or not 0 < bill["remaining_seconds"] <= 3600
            or type(bill.get("reserved_epochs")) is not int or bill["reserved_epochs"] < 0
            or not isinstance(run.get("tpe_publication"), dict)
            or run["tpe_publication"].get("phase") != "published"):
        raise ValueError("finalization supervision requires unused published authority")
    _stage_names(run)
    return root, {**binding, "version": "tpe-finalization-supervision-v1", "baseline_sha256": _digest(baseline)}


def _current(repository, root, baseline, token=None):
    before = repository.get_run_with_order(root.name)
    authorities = capture_delivery_authorities(repository, before, cancellation_token=token)
    original = baseline["authorities"]
    if list(authorities[:-1]) != original[:-1] or before["order"] != original[-1]["order"]:
        raise ValueError("finalization supervision ancestor or order changed")
    source = original[-1]["run"]
    claim = dict(version="tpe-finalization-v1", phase="finalizing", run_id=root.name,
                 before_run=source, source_bill_sha256=_digest(source["tpe_publication_settlement"]),
                 run_success_authorized=False)
    if before["run"].get("status") == "succeeded":
        from dsnnml.service.tpe_completion import inspect_completion_binding

        entry = inspect_completion_binding(repository, root.parent, root.name, cancellation_token=token)
        if entry["before_run"] != source:
            raise ValueError("finalization completion differs from original armed source")
        return authorities
    finalization = before["run"].get("tpe_finalization")
    if type(finalization) is dict and finalization.get("phase") in {"failed", "canceled"}:
        _worker_failure(root, source, before["run"])
        return authorities
    # An unconfirmed claim is not a settled failure or success.
    if before["run"] not in (source, {**source, "tpe_finalization": claim}):
        raise ValueError("finalization stop is outside the uncommitted claim window")
    return authorities


class TPEFinalizationStopRecorder:
    """One original armed owner; saved JSON cannot construct a replacement."""

    def __init__(self, repository, request, order):
        self.repository = repository
        self.request, self.order = copy.deepcopy((request, order))
        root, _ = _binding(self.request, self.order)
        before = repository.get_run_with_order(root.name)
        self.baseline = dict(version="tpe-finalization-baseline-v1", run_id=root.name,
            authorities=list(capture_delivery_authorities(repository, before)))
        self.root, self.binding = _bound(self.request, self.order, self.baseline)
        self.armed = self.recorded = False

    def arm(self):
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if (self.armed or self.recorded or any(os.path.lexists(path) for path in _paths(self.root))
                    or os.path.lexists(self.root / "tpe-completion")
                    or _bound(self.request, self.order, self.baseline) != (self.root, self.binding)):
                raise ValueError("finalization supervision cannot reuse a start or partial completion")
            self.repository._assert_authority(connection, self.baseline["authorities"])
            _publish(_paths(self.root)[0], self.baseline)
            _publish(_paths(self.root)[1], self.binding)
            self.armed = True

    def record(self, stopped):
        if not self.armed or self.recorded or type(stopped) is not dict or "linux" not in stopped:
            raise ValueError("finalization stop requires its original armed Linux owner")
        stopped = copy.deepcopy(stopped)
        _validate_stop(stopped, binding=self.binding, root=self.root)
        if (_read(_paths(self.root)[0]) != _bytes(self.baseline)
                or _read(_paths(self.root)[1]) != _bytes(self.binding)):
            raise ValueError("finalization startup binding changed")
        authorities = _current(self.repository, self.root, self.baseline)
        receipt = dict(binding=self.binding, stopped=stopped, recovery_authorized=False, run_success_authorized=False)
        current = authorities[-1]["run"].get("tpe_finalization", {})
        if current.get("phase") in {"failed", "canceled"}:
            cancellation = (_original_cancellation(self.root, self.order, current["before_run"])
                            if current["phase"] == "canceled" else None)
            _returned_failure_response(self.root, self.binding, stopped, current, cancellation)
            receipt["worker_finalization"] = copy.deepcopy(current)
            if cancellation is not None:
                receipt["cancellation_request"] = cancellation
        elif current.get("phase") == "finalizing":
            stage = self.root / ".linux-tpe-stages" / stopped["linux"]["binding_sha256"]
            if _decode(_read(stage / "stopped.json"))["reason"] == "owner_cancel":
                _forced_cancellation_stop(self.root, stopped)
                receipt["cancellation_request"] = _original_cancellation(
                    self.root, self.order, self.baseline["authorities"][-1]["run"])
        _publish(_paths(self.root)[2], receipt)
        self.recorded = True


def inspect_finalization_stopped(repository, request, order, *, cancellation_token=None):
    """Read actual stop, not numerical completion or a settled budget ledger."""
    from dsnnml.service.linux_tpe_binding import read_formal

    def check():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_finalization_stop_observation")

    check()
    root, _ = _binding(request, order)
    paths = _paths(root)
    raw = [_read(path) for path in paths]
    baseline, start, receipt = [_decode(value) for value in raw]
    _, binding = _bound(request, order, baseline)
    if (start != binding or raw[:2] != [_bytes(baseline), _bytes(binding)]
            or not _receipt_shape(receipt)
            or receipt["binding"] != binding or receipt["recovery_authorized"] is not False
            or receipt["run_success_authorized"] is not False
            or read_formal(root, binding, paths[2].name) != receipt):
        raise ValueError("finalization formal stop differs from original start")
    authorities = _current(repository, root, baseline, cancellation_token)
    worker = authorities[-1]["run"].get("tpe_finalization", {})
    cancellation = None
    if worker.get("phase") in {"failed", "canceled"}:
        if receipt.get("worker_finalization") != worker:
            raise ValueError("finalization receipt lost original worker accounting")
        cancellation = _receipt_cancellation(root, order, baseline["authorities"][-1]["run"], receipt)
        _returned_failure_response(root, binding, receipt["stopped"], worker, cancellation)
    elif "worker_finalization" in receipt:
        raise ValueError("finalization receipt has an unrelated worker failure")
    elif "cancellation_request" in receipt:
        if worker.get("phase") != "finalizing":
            raise ValueError("forced finalization cancellation requires its original uncommitted claim")
        cancellation = _receipt_cancellation(root, order, baseline["authorities"][-1]["run"], receipt)
    bill = baseline["authorities"][-1]["run"]["tpe_publication_settlement"]
    stopped = receipt["stopped"]
    elapsed = stopped["elapsed_seconds"]
    charged = bill["charged_seconds"] + elapsed
    if not _seconds(charged):
        raise ValueError("finalization stopped cumulative upper cost is invalid")
    check()
    check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
    if ([_read(path) for path in paths] != raw
            or read_formal(root, binding, paths[2].name) != receipt
            or _current(repository, root, baseline, cancellation_token) != authorities
            or ((worker.get("phase") in {"failed", "canceled"} or "cancellation_request" in receipt)
                and _receipt_cancellation(root, order, baseline["authorities"][-1]["run"], receipt) != cancellation)):
        raise ValueError("finalization stopped evidence changed during observation")
    return dict(version="tpe-finalization-stop-evidence-v1", run_id=root.name,
                baseline_sha256=binding["baseline_sha256"], receipt_sha256=hashlib.sha256(raw[2]).hexdigest(),
                source_bill_sha256=_digest(bill), elapsed_seconds_upper_bound=elapsed,
                charged_seconds_upper_bound=charged,
                remaining_seconds_lower_bound=max(0., bill["remaining_seconds"] - elapsed),
                reserved_epochs=bill["reserved_epochs"], exitcode=stopped["tree"]["exitcode"],
                timed_out=stopped["timed_out"], settlement_performed=False,
                recovery_authorized=False, run_success_authorized=False,
                pending_checks=["finalization_history_and_numerical_proof", "cost_settlement", "failure_closure", "retry_admission"])


def _interrupted_cost(root, order, authorities, token=None):
    """Bind original stop and ordered prefix; numerical history belongs to caller."""
    from dsnnml.service.linux_tpe_binding import read_formal
    from dsnnml.service.linux_tpe_reconcile import _training_handoff
    from dsnnml.service.pod_process_identity import observe_pod_process
    from dsnnml.service.tpe_completion import _finalization_cost, _partial_finalization_files
    from dsnnml.service.tpe_selection_supervision import _request_for

    if token is not None:
        token.raise_if_requested("tpe_finalization_interrupted_binding")
    paths = _paths(root)
    raw = [_read(path) for path in paths]
    baseline, start, receipt = [_decode(value) for value in raw]
    _, binding = _bound(_request_for(root, order), order, baseline)
    if (raw[:2] != [_bytes(baseline), _bytes(binding)] or start != binding
            or not _receipt_shape(receipt)
            or receipt["binding"] != binding or receipt["recovery_authorized"] is not False
            or receipt["run_success_authorized"] is not False
            or read_formal(root, binding, paths[2].name) != receipt
            or not authorities or list(authorities[:-1]) != baseline["authorities"][:-1]
            or authorities[-1]["order"] != order):
        raise ValueError("interrupted finalization lacks its original stop")
    source = baseline["authorities"][-1]["run"]
    cancellation = _receipt_cancellation(root, order, source, receipt)
    names = _stage_names(source)
    publication = _decode(_read(root / names[-1]))["binding"]
    prefix = _training_handoff(root, publication, names=names, _sealed=True,
                               _owner_stopped=False, _following=(binding,))
    stopped = receipt["stopped"]
    launch = stopped["linux"]["launch"]
    stage = root / ".linux-tpe-stages" / stopped["linux"]["binding_sha256"]
    original_stop = _decode(_read(stage / "stopped.json"))
    guardian = _decode(_read(stage / "binding.json"))["guardian"]
    returned = "worker_finalization" in receipt
    if returned:
        worker_cost = _worker_failure(root, source, {**source, "tpe_finalization": receipt["worker_finalization"]})
        _returned_failure_response(root, binding, stopped, worker_cost, cancellation)
    elif (stopped["tree"]["exitcode"] == 0
            or original_stop["reason"] not in ({"completed", "owner_lost", "deadline"}
                                              | ({"owner_cancel"} if cancellation is not None else set()))
            or original_stop["response_sha256"] is not None or os.path.lexists(stage / "response.json")):
        raise ValueError("finalization interruption requires an exact unreturned stage")
    if (launch["owner"] != prefix[-1][0]["stopped"]["linux"]["launch"]["owner"]
            or launch["started_ns"] < prefix[-1][2]["stopped_ns"]):
        raise ValueError("finalization interruption requires an exact unreturned ordered stage")
    identities = (guardian, launch["owner"]) if original_stop["reason"] == "owner_lost" else (guardian,)
    for identity in identities:
        if observe_pod_process(identity["identity"], expected_sha256=identity["sha256"])["status"] != "stopped":
            raise ValueError("finalization supervisor or lost owner stop is unproven")
    phase = "canceled" if cancellation is not None else "failed"
    cost = _finalization_cost(root.name, source, phase, stopped["elapsed_seconds"])
    if not _seconds(cost["charged_seconds"]):
        raise ValueError("interrupted finalization cost overflow")
    cost.update(time_scope="through_original_finalization_stop",
                error_type=("CancellationRequested" if cancellation is not None else
                            "LinuxFinalizationReturnedFailure" if returned else "LinuxFinalizationInterrupted"),
                files_may_exist=os.path.lexists(root / "tpe-completion"), partial_files=_partial_finalization_files(root),
                supervision={"baseline_sha256": binding["baseline_sha256"],
                             "receipt_sha256": hashlib.sha256(raw[2]).hexdigest(),
                             "stage_prefix_sha256": _digest(prefix)})
    if token is not None:
        token.raise_if_requested("tpe_finalization_interrupted_binding_checked")
    if ([_read(path) for path in paths] != raw or read_formal(root, binding, paths[2].name) != receipt
            or _training_handoff(root, publication, names=names, _sealed=True,
                                 _owner_stopped=False, _following=(binding,)) != prefix
            or _partial_finalization_files(root) != cost["partial_files"]
            or os.path.lexists(root / "tpe-completion") != cost["files_may_exist"]
            or _receipt_cancellation(root, order, source, receipt) != cancellation):
        raise ValueError("finalization stop or ordered prefix changed during accounting")
    return baseline, cost


def inspect_finalization_cost_binding(root, order, cost, authorities, *, cancellation_token=None):
    """Reprove the stop-derived cost even in closed historical projections."""
    _, expected = _interrupted_cost(root, order, authorities, cancellation_token)
    if cost != expected:
        raise ValueError("finalization accounting differs from original stopped cost")
    return expected


def inspect_interrupted_finalization(repository, request, order, *, cancellation_token=None):
    """Reprove publication, ancestry and original interrupted cost without writes."""
    from dsnnml.service.tpe_cnn_execution import _Deadline
    from dsnnml.service.tpe_completion import _FinalizationReader, inspect_tpe_completion
    from dsnnml.service.tpe_delivery_audit import observe_historical_view

    token = _Deadline(3600, cancellation_token)
    root, _ = _binding(request, order)
    before = repository.get_run_with_order(root.name)
    authorities = capture_delivery_authorities(repository, before, cancellation_token=token)
    baseline, cost = _interrupted_cost(root, order, authorities, token)
    source = baseline["authorities"][-1]["run"]
    claim = dict(version="tpe-finalization-v1", phase="finalizing", run_id=root.name,
                 before_run=source, source_bill_sha256=_digest(source["tpe_publication_settlement"]),
                 run_success_authorized=False)
    allowed = [{**source, "tpe_finalization": claim}, {**source, "tpe_finalization": cost}]
    receipt = _decode(_read(_paths(root)[2]))
    if "worker_finalization" in receipt:
        allowed.append({**source, "tpe_finalization": receipt["worker_finalization"]})
    if before["run"] not in allowed:
        raise ValueError("interrupted finalization requires its original claim or exact settled cost")
    frozen = tuple(baseline["authorities"])
    reader = _FinalizationReader(repository, authorities, frozen, token)
    def inspect_history():
        check_delivery_authorities(repository, authorities, cancellation_token=token)
        if _interrupted_cost(root, order, authorities, token) != (baseline, cost):
            raise ValueError("finalization interrupted cost changed before numerical inspection")
        result = inspect_tpe_completion(reader, root.parent, root.name, cancellation_token=token)
        # No new callback after this original-stop check. The enclosing full
        # actual-state observation also fences numerical history and ancestry.
        if _interrupted_cost(root, order, authorities) != (baseline, cost):
            raise ValueError("finalization interrupted cost changed during numerical inspection")
        check_delivery_authorities(repository, authorities)
        return result

    evidence = observe_historical_view(repository, root.parent, root.name, reader, authorities, frozen,
        inspect_history, cancellation_token=token, _multi=False)
    if _interrupted_cost(root, order, authorities) != (baseline, cost):
        raise ValueError("finalization interrupted evidence changed after observation")
    check_delivery_authorities(repository, authorities)
    return dict(version="tpe-finalization-interruption-evidence-v1", run_id=root.name,
                authority_sha256=_digest(authorities), publication_evidence_sha256=_digest(evidence),
                finalization=cost, settlement_performed=before["run"]["tpe_finalization"] == cost,
                recovery_authorized=False, run_success_authorized=False)


def settle_interrupted_finalization(repository, request, order, *, cancellation_token=None):
    """Commit the original stopped cost once; never close or retry by inference."""
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token)
    original = inspect_interrupted_finalization(repository, request, order, cancellation_token=cancellation_token)
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_finalization_interruption_settlement")
        if inspect_interrupted_finalization(repository, request, order, cancellation_token=cancellation_token) != original:
            raise ValueError("interrupted finalization changed before settlement")
        if original["settlement_performed"]:
            return original["finalization"], True
        repository._upsert_run(connection, {**before["run"], "tpe_finalization": original["finalization"]})
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_finalization_interruption_before_commit")
        if inspect_interrupted_finalization(repository, request, order, cancellation_token=cancellation_token) != original:
            raise ValueError("interrupted finalization changed before commit")
    return original["finalization"], False


def _completed_handoff(repository, request, order, token=None):
    """Read committed finalization, original stop and successful stage prefix."""
    from dsnnml.service.linux_tpe_reconcile import _training_handoff
    from dsnnml.service.pod_process_identity import observe_pod_process

    report = inspect_finalization_stopped(repository, request, order, cancellation_token=token)
    root, _ = _binding(request, order)
    record = repository.get_run_with_order(root.name)
    run = record["run"]
    if run.get("status") != "succeeded":
        raise ValueError("completed finalization requires its actual committed success")
    receipt = _decode(_read(_paths(root)[2]))
    binding, stopped = receipt["binding"], receipt["stopped"]
    names = _stage_names(run)
    publication = _decode(_read(root / names[-1]))["binding"]
    prefix = _training_handoff(root, publication, names=names, _sealed=True,
                               _owner_stopped=False, _following=(binding,))
    launch = stopped["linux"]["launch"]
    stage = root / ".linux-tpe-stages" / stopped["linux"]["binding_sha256"]
    raw_stop = _decode(_read(stage / "stopped.json"))
    guardian = _decode(_read(stage / "binding.json"))["guardian"]
    if (launch["owner"] != prefix[-1][0]["stopped"]["linux"]["launch"]["owner"]
            or launch["started_ns"] < prefix[-1][2]["stopped_ns"]
            or observe_pod_process(guardian["identity"], expected_sha256=guardian["sha256"])["status"] != "stopped"
            or raw_stop["reason"] not in {"completed", "owner_lost"} or report["timed_out"]
            or report["remaining_seconds_lower_bound"] <= 0
            or report["elapsed_seconds_upper_bound"] < run["tpe_finalization"]["elapsed_seconds"]):
        raise ValueError("completed finalization lacks an ordered stop within budget")
    if raw_stop["reason"] == "owner_lost":
        owner = launch["owner"]
        if observe_pod_process(owner["identity"], expected_sha256=owner["sha256"])["status"] != "stopped":
            raise ValueError("committed finalization original service stop is unproven")
    expected_result = dict(component=request.envelope.component, node_id=request.envelope.node_id,
        stage_id=request.envelope.stage_id, metrics={}, artifacts={}, output_artifacts={},
        outputs={"completed_run_sha256": _digest(run)})
    response_observed = os.path.lexists(stage / "response.json")
    if response_observed:
        response_raw = _read(stage / "response.json")
        if (raw_stop["reason"] != "completed" or report["exitcode"] != 0
                or _decode(response_raw) != dict(schema_version="1.0", request_id=request.request_id,
                                                status="succeeded", result=expected_result)
                or hashlib.sha256(response_raw).hexdigest() != raw_stop["response_sha256"]):
            raise ValueError("finalization response differs from protected completed Run")
    elif report["exitcode"] == 0 or raw_stop["response_sha256"] is not None:
        raise ValueError("unreturned committed finalization lacks its original abnormal exit")
    budget = dict(version="tpe-finalization-completed-stop-v1", completed_run_sha256=_digest(run),
                  source_bill_sha256=report["source_bill_sha256"], receipt_sha256=report["receipt_sha256"],
                  stage_prefix_sha256=_digest(prefix),
                  charged_seconds=report["charged_seconds_upper_bound"],
                  remaining_seconds=report["remaining_seconds_lower_bound"],
                  reserved_epochs=report["reserved_epochs"], time_scope="through_original_finalization_stop",
                  run_cost_rewritten=False, recovery_authorized=False)
    return report, budget, response_observed


def load_completed_supervised_finalization(repository, request, order, *, cancellation_token=None):
    """Reprove success and supplementary stop cost without rewriting either."""
    from dsnnml.service.tpe_completion import _FinalizationReader, load_completed_tpe_run
    from dsnnml.service.tpe_delivery_audit import observe_historical_view

    root, _ = _binding(request, order)
    before = repository.get_run_with_order(root.name)
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token)
    stopped, budget, response_observed = _completed_handoff(repository, request, order, cancellation_token)
    reader = _FinalizationReader(repository, authorities, authorities, cancellation_token)
    proved = observe_historical_view(repository, root.parent, root.name, reader, authorities, authorities,
        lambda: load_completed_tpe_run(reader, root.parent, root.name, cancellation_token=cancellation_token),
        cancellation_token=cancellation_token, _multi=False)
    if (proved["run"] != before["run"]
            or _completed_handoff(repository, request, order) != (stopped, budget, response_observed)):
        raise ValueError("completed finalization changed during full revalidation")
    check_delivery_authorities(repository, authorities)
    return dict(run=proved["run"], stopped=stopped, supervised_budget=budget, response_observed=response_observed)


def _finalization_worker(context):
    from dsnnml.service.node_runner import NodeExecutionRequest, NodeExecutionResult
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_cnn_execution import _Deadline
    from dsnnml.service.tpe_completion import complete_tpe_run

    if not callable(context.remaining_budget):
        raise ValueError("finalization worker requires its original owner deadline")
    root = context.runtime.local_workspace().absolute()
    repository = ProductionOrderRepository(root.parent)
    before = repository.get_run_with_order(root.name)
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    baseline = _decode(_read(_paths(root)[0]))
    _, binding = _bound(request, before["order"], baseline)
    if (baseline["authorities"][-1] != before or _read(_paths(root)[1]) != _bytes(binding)
            or list(capture_delivery_authorities(repository, before)) != baseline["authorities"]):
        raise ValueError("finalization worker differs from original armed authority")
    token = _Deadline(context.remaining_budget(), context.cancellation_token)
    run, replayed = complete_tpe_run(repository, root.parent, root.name, cancellation_token=token)
    if replayed:
        raise ValueError("finalization worker cannot redispatch committed work")
    return NodeExecutionResult(outputs={"completed_run_sha256": _digest(run)})


def execute_owned_finalization(repository, jobs_root, run_id, *, cancellation_token=None):
    """Finalize once or re-read committed work; supplementary cost is not a rewrite."""
    from pathlib import Path

    from dsnnml.service.tpe_root_dispatch import _execute
    from dsnnml.service.tpe_selection_supervision import _request_for

    before = repository.get_run_with_order(run_id)
    if not isinstance(before, dict):
        raise ValueError("finalization requires its registered Run")
    root = Path(jobs_root).absolute() / run_id
    order = before["order"]
    request = _request_for(root, order)
    if before["run"].get("status") == "succeeded":
        return {**load_completed_supervised_finalization(repository, request, order,
                    cancellation_token=cancellation_token), "already_completed": True}
    owner = TPEFinalizationStopRecorder(repository, request, order)
    seconds = before["run"]["tpe_publication_settlement"]["remaining_seconds"]
    returned = _execute(request, _finalization_worker, owner, seconds, cancellation_token)
    proved = load_completed_supervised_finalization(repository, request, order, cancellation_token=cancellation_token)
    if returned.outputs != {"completed_run_sha256": _digest(proved["run"])}:
        raise ValueError("finalization return differs from revalidated completion")
    return {**proved, "already_completed": False}
