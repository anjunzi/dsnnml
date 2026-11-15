"""Original Linux stop for an uncommitted selected finalization claim.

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
    bill, selection = run.get("tpe_publication_settlement"), run.get("tpe_selection_settlement")
    if (before.get("order") != order or run.get("job_id") != root.name or run.get("status") != "running"
            or run.get("device") != "cpu" or run.get("internal_execution_contract") != CONTRACT
            or any(key in run for key in ("tpe_completion", "tpe_finalization", "tpe_delivery_recovery"))
            or not isinstance(selection, dict) or selection.get("phase") != "selected"
            or selection.get("settlement_performed") is not True
            or not isinstance(bill, dict) or bill.get("version") != "tpe-publication-settlement-v1"
            or bill.get("phase") != "published" or bill.get("settlement_performed") is not True
            or bill.get("run_success_authorized") is not False
            or not _seconds(bill.get("charged_seconds")) or not _seconds(bill.get("remaining_seconds"))
            or not 0 < bill["remaining_seconds"] <= 3600
            or type(bill.get("reserved_epochs")) is not int or bill["reserved_epochs"] < 0
            or not isinstance(run.get("tpe_publication"), dict)
            or run["tpe_publication"].get("phase") != "published"):
        raise ValueError("finalization supervision requires unused selected published authority")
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
    # No settled failure/success is inferred from these observations. Later
    # windows need their own exact committed-state validation before extension.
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
        _current(self.repository, self.root, self.baseline)
        _publish(_paths(self.root)[2], dict(binding=self.binding, stopped=stopped,
                                          recovery_authorized=False, run_success_authorized=False))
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
            or type(receipt) is not dict
            or set(receipt) != {"binding", "stopped", "recovery_authorized", "run_success_authorized"}
            or receipt["binding"] != binding or receipt["recovery_authorized"] is not False
            or receipt["run_success_authorized"] is not False
            or read_formal(root, binding, paths[2].name) != receipt):
        raise ValueError("finalization formal stop differs from original start")
    authorities = _current(repository, root, baseline, cancellation_token)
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
            or _current(repository, root, baseline, cancellation_token) != authorities):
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
            or type(receipt) is not dict
            or set(receipt) != {"binding", "stopped", "recovery_authorized", "run_success_authorized"}
            or receipt["binding"] != binding or receipt["recovery_authorized"] is not False
            or receipt["run_success_authorized"] is not False
            or read_formal(root, binding, paths[2].name) != receipt
            or not authorities or list(authorities[:-1]) != baseline["authorities"][:-1]
            or authorities[-1]["order"] != order or os.path.lexists(root / "cancel-request.json")):
        raise ValueError("interrupted finalization lacks its original non-canceled stop")
    source = baseline["authorities"][-1]["run"]
    names = (("tpe-supervised-exit.json",) if source["attempt"] == 1 else
             ("tpe-retry-verification-exit.json", "tpe-retry-preparation-exit.json", "tpe-retry-supervised-exit.json"))
    names += ("tpe-selection-exit.json", "tpe-export-supervised-exit.json", "tpe-publication-supervised-exit.json")
    publication = _decode(_read(root / names[-1]))["binding"]
    prefix = _training_handoff(root, publication, names=names, _sealed=True,
                               _owner_stopped=False, _following=(binding,))
    stopped = receipt["stopped"]
    launch = stopped["linux"]["launch"]
    stage = root / ".linux-tpe-stages" / stopped["linux"]["binding_sha256"]
    original_stop = _decode(_read(stage / "stopped.json"))
    guardian = _decode(_read(stage / "binding.json"))["guardian"]
    if (stopped["tree"]["exitcode"] == 0 or original_stop["reason"] not in {"completed", "owner_lost", "deadline"}
            or original_stop["response_sha256"] is not None or os.path.lexists(stage / "response.json")
            or launch["owner"] != prefix[-1][0]["stopped"]["linux"]["launch"]["owner"]
            or launch["started_ns"] < prefix[-1][2]["stopped_ns"]):
        raise ValueError("finalization interruption requires an exact unreturned ordered stage")
    identities = (guardian, launch["owner"]) if original_stop["reason"] == "owner_lost" else (guardian,)
    for identity in identities:
        if observe_pod_process(identity["identity"], expected_sha256=identity["sha256"])["status"] != "stopped":
            raise ValueError("finalization supervisor or lost owner stop is unproven")
    cost = _finalization_cost(root.name, source, "failed", stopped["elapsed_seconds"])
    if not _seconds(cost["charged_seconds"]):
        raise ValueError("interrupted finalization cost overflow")
    cost.update(time_scope="through_original_finalization_stop", error_type="LinuxFinalizationInterrupted",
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
            or os.path.lexists(root / "cancel-request.json")):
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
    if before["run"] not in ({**source, "tpe_finalization": claim}, {**source, "tpe_finalization": cost}):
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
