"""Consume original guardian receipts after owner loss; never launch or mint one.

Qualified restart windows include interrupted scalar root/child training,
registered child training before claim or execution starts,
child terminal files whose execution commit is unconfirmed or failed, and
verification/import before or after claim, including persisted failure,
unconfirmed commits and sealed success before the next stage starts.
Other windows stay unresolved.
"""
import hashlib
import os
import sys
from pathlib import Path

from dsnnml.service import linux_tpe_process as process
from dsnnml.service.linux_tpe_binding import _digest, read_formal
from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.pod_process_identity import observe_pod_process
from dsnnml.service.tpe_order_contract import CONTRACT, prepare_tpe_order
from dsnnml.service.tpe_supervision import _binding, inspect_tpe_stopped


def _stopped_root(root, binding, request, order):
    directory = root / ".linux-tpe-stages" / _digest(binding)
    receipt = read_formal(root, binding, "tpe-supervised-exit.json")
    stopped = process._json(directory / "stopped.json")
    launch = receipt["stopped"]["linux"]["launch"]
    captured = process._json(directory / "binding.json")
    if (stopped["reason"] != "owner_lost" or (root / "tpe/attempt-terminal.json").exists()
            or set((root / ".linux-tpe-stages").iterdir()) != {directory}):
        raise ValueError("Linux root takeover requires its sole interrupted search stage")
    # Process absence alone is never tree-stop evidence; the formal receipt
    # separately proves all owned numerical children reaped.
    for identity in (launch["owner"], captured["guardian"]):
        if observe_pod_process(identity["identity"], expected_sha256=identity["sha256"])["status"] != "stopped":
            raise ValueError("Linux takeover owner or guardian stop unproven")
    return receipt, inspect_tpe_stopped(request, order)


def reconcile_root_interruption(repository, jobs_root, run_id):
    """Close only a proved root interruption; no retry/dispatch authorization."""
    if not sys.platform.startswith("linux"):
        raise ValueError("Linux owner takeover requires Linux")
    before = repository.get_run_with_order(run_id)
    run = before["run"]
    if (run.get("status") != "running" or run.get("source_job_id") or run.get("attempt") != 1
            or run.get("root_job_id") != run_id or run.get("internal_execution_contract") != CONTRACT
            or any(k.startswith("tpe_") for k in run)):
        raise ValueError("Linux restart requires an interrupted scalar root authority")
    root = Path(jobs_root).absolute() / run_id
    context = prepare_tpe_order(before["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}",
                                   context.envelope, context.runtime)
    _, binding = _binding(request, before["order"])
    def inspect():
        return _stopped_root(root, binding, request, before["order"])

    original = inspect()

    def recheck():
        if repository.get_run_with_order(run_id) != before or inspect() != original:
            raise ValueError("Linux takeover authority or formal evidence changed")

    recheck()
    from dsnnml.service.tpe_failure_completion import close_root_training_interruption
    return close_root_training_interruption(repository, jobs_root, run_id,
        error="Linux original owner exited; guardian proved stopped search",
        _precommit_check=recheck)[0]


def reconcile_selection_interruption(repository, jobs_root, run_id):
    """Consume an original selection stop after owner exit; never redispatch."""
    from dsnnml.service import tpe_selection_supervision as selection
    from dsnnml.service.tpe_attempt_evidence import _decode, _read

    before = repository.get_run_with_order(run_id)
    if (not sys.platform.startswith("linux") or before["run"].get("status") != "running"
            or before["run"].get("internal_execution_contract") != CONTRACT
            or before["run"].get("device") != "cpu"):
        raise ValueError("selection takeover requires a running Linux scalar CPU Run")
    root = Path(jobs_root).absolute() / run_id
    request = selection._request_for(root, before["order"])
    binding = _decode(_read(root / "tpe-selection-start.json"))
    original = read_formal(root, binding, "tpe-selection-exit.json")

    def recheck():
        if read_formal(root, binding, "tpe-selection-exit.json") != original:
            raise ValueError("selection takeover original receipt changed")
        owner = original["stopped"]["linux"]["launch"]["owner"]
        if observe_pod_process(owner["identity"], expected_sha256=owner["sha256"])["status"] != "stopped":
            raise ValueError("selection takeover original service owner stop unproven")

    recheck()
    selection.settle_interrupted_selection(repository, request, before["order"], _precommit_check=recheck)
    entry = root / selection.DIRECTORY / "entry.json"
    error = (_decode(_read(entry))["error"] if os.path.lexists(entry)
             else "Linux original owner exited; guardian proved stopped selection")

    class OriginalOwnerStopped:
        def raise_if_requested(self, point):
            recheck()

    return selection.close_selection_failure(repository, jobs_root, run_id, error=error,
                                              cancellation_token=OriginalOwnerStopped())[0]


def reconcile_export_interruption(repository, jobs_root, run_id):
    """Close original stopped export failures; partial files are never promoted."""
    from dsnnml.service.tpe_attempt_evidence import _decode, _read
    from dsnnml.service.tpe_export_supervision import settle_export_supervision
    from dsnnml.service.tpe_failure_completion import (
        close_delivery_cancellation,
        close_delivery_failure,
    )
    from dsnnml.service.tpe_selection_supervision import _request_for

    before = repository.get_run_with_order(run_id)
    if (not sys.platform.startswith("linux") or before["run"].get("status") != "running"
            or before["run"].get("internal_execution_contract") != CONTRACT
            or before["run"].get("device") != "cpu"):
        raise ValueError("export takeover requires a running Linux scalar CPU Run")
    if before["run"].get("tpe_delivery_reservation", {}).get("phase") == "exported":
        from dsnnml.service.linux_tpe_postexport import reconcile_postexport_gap

        return reconcile_postexport_gap(repository, jobs_root, run_id)
    root = Path(jobs_root).absolute() / run_id
    request = _request_for(root, before["order"])
    binding = _decode(_read(root / "tpe-export-supervision-start.json"))
    prefix = (("tpe-retry-verification-exit.json", "tpe-retry-preparation-exit.json",
               "tpe-retry-supervised-exit.json") if before["run"].get("source_job_id")
              else ("tpe-supervised-exit.json",))
    names = (*prefix, "tpe-selection-exit.json", "tpe-export-supervised-exit.json")
    phase = before["run"].get("tpe_delivery_reservation", {}).get("phase")
    returned = phase in {"failed", "canceled"}
    uncommitted = phase == "executing" and os.path.lexists(root / "tpe-delivery/terminal.json")

    def inspect():
        if returned:
            return _returned_export_handoff(root, binding, before, names)
        if uncommitted:
            return _uncommitted_export_handoff(root, binding, before, names)
        proof = _training_handoff(root, binding, names=names)
        stage = root / ".linux-tpe-stages" / _digest(binding)
        if (os.path.lexists(stage / "response.json") or os.path.lexists(root / "tpe-delivery/terminal.json")
                or proof[-1][2]["tree"]["exitcode"] == 0):
            raise ValueError("export takeover requires an interrupted unreturned execution")
        return proof

    original = inspect()

    class OriginalOwnerStopped:
        def raise_if_requested(self, point):
            # These are proof/transaction boundaries, not each file-hashing
            # progress callback. Full source inspectors retain their own byte
            # rechecks; rescanning the whole stopped prefix per file makes a
            # child history recursively expensive without another commit guard.
            if point in {"tpe_interrupted_export_inspection", "tpe_before_export_settlement",
                         "tpe_failure_close_entry", "tpe_failure_before_commit",
                         "tpe_failure_before_snapshot_repair", "tpe_failure_before_status_replace"} and inspect() != original:
                raise ValueError("export takeover original stage prefix changed")

    token = OriginalOwnerStopped()
    settle_export_supervision(repository, request, before["order"], interrupted=not (returned or uncommitted),
                              uncommitted=uncommitted, cancellation_token=token)
    canceled = (returned and phase == "canceled") or (uncommitted and original[-1] is not None)
    category = "cancellation" if canceled else "failure"
    entry = root / ("tpe-delivery-" + category + "-completion/entry.json")
    error = (_decode(_read(entry))["error"] if os.path.lexists(entry)
             else "Linux original owner exited; guardian proved stopped export")
    if canceled:
        reason = _decode(_read(entry))["error"] if os.path.lexists(entry) else original[-1]["reason"]
        # Cancellation reasons may be empty. Supply closure diagnostics without
        # rewriting the original request/response or relaxing their byte proof.
        if not reason.strip():
            reason = error
        return close_delivery_cancellation(repository, jobs_root, run_id, reason=reason, cancellation_token=token)[0]
    return close_delivery_failure(repository, jobs_root, run_id, error=error, cancellation_token=token)[0]


def _returned_export_handoff(root, binding, record, names, *, _allow_current_owner=False):
    """Original returned failure/cancel with exact stage prefix, never success.

    Full export accounting and numerical history are checked by the existing
    settlement reader. This proves the original response, terminal and owner
    stop at each takeover boundary; it cannot authorize a missing response.
    """
    from dsnnml.service.tpe_attempt_evidence import _decode, _read
    from dsnnml.service.tpe_selection_supervision import _selection_cancellation

    owner_stopped = True
    if _allow_current_owner:
        from dsnnml.service.pod_process_identity import capture_pod_process

        original_owner = read_formal(root, binding, "tpe-export-supervised-exit.json")["stopped"]["linux"]["launch"]["owner"]
        # Normal online closure is allowed only to the exact live original
        # owner, not any process that happens to observe another live owner.
        owner_stopped = original_owner != capture_pod_process(os.getpid())
    proof = _training_handoff(root, binding, names=names, _sealed=True, _owner_stopped=owner_stopped)
    stage = root / ".linux-tpe-stages" / _digest(binding)
    paths = (root / "tpe-delivery/terminal.json", stage / "request.json", stage / "response.json",
             root / "tpe-export-reserved.json")
    raw = [_read(path) for path in paths]
    terminal, response, reserved = _decode(raw[0]), _decode(raw[2]), _decode(raw[3])
    phase = terminal.get("phase") if type(terminal) is dict else None
    terminal_keys = {"version", "run_id", "phase", "reservation_sha256", "execution_elapsed_seconds",
                     "charged_seconds", "remaining_seconds", "reserved_epochs", "artifacts", "error_type",
                     "publication_authorized"}
    if (phase not in {"failed", "canceled"} or set(terminal) != terminal_keys or type(reserved) is not dict
            or terminal["version"] != "tpe-export-terminal-v1"
            or record["run"].get("tpe_delivery_reservation") != {**reserved, **terminal}
            or terminal.get("run_id") != root.name or terminal.get("publication_authorized") is not False
            or terminal.get("artifacts") != {} or type(terminal.get("error_type")) is not str
            or not terminal["error_type"].isidentifier() or len(terminal["error_type"]) > 200
            or (terminal["error_type"] == "CancellationRequested") != (phase == "canceled")
            or hashlib.sha256(raw[1]).hexdigest() != binding["request_sha256"]
            or hashlib.sha256(raw[2]).hexdigest() != proof[-1][2]["response_sha256"]
            or proof[-1][0]["stopped"]["timed_out"]):
        raise ValueError("returned export differs from original failed terminal and stop")
    cancellation = None
    if phase == "canceled":
        cancellation, _ = _selection_cancellation(root, record["order"], record["run"], binding,
                                                   proof[-1][0]["stopped"])
    elif (type(response) is not dict or set(response) != {"schema_version", "request_id", "status", "error"}
            or response["schema_version"] != "1.0" or response["request_id"] != binding["request_id"]
            or response["status"] != "failed" or type(response["error"]) is not str or not response["error"].strip()):
        raise ValueError("returned export lacks its original failed response")
    if ([_read(path) for path in paths] != raw
            or _training_handoff(root, binding, names=names, _sealed=True, _owner_stopped=owner_stopped) != proof):
        raise ValueError("returned export original evidence changed")
    return proof, tuple(raw), cancellation


def _uncommitted_export_handoff(root, binding, record, names):
    """Prove original owner loss with an uncommitted terminal, never success.

    The normal uncommitted inspector still revalidates numerical selection and
    budget before settlement/closure. This also guards a pending status copy.
    Failed/canceled terminals additionally require the original sealed file hashes.
    """
    from dsnnml.export.signing import sha256_file
    from dsnnml.service.tpe_attempt_evidence import _decode, _read

    proof = _training_handoff(root, binding, names=names)
    stage = root / ".linux-tpe-stages" / _digest(binding)
    paths = (root / "tpe-delivery/terminal.json", stage / "request.json", root / "tpe-export-reserved.json")
    raw = [_read(path) for path in paths]
    terminal, reserved = _decode(raw[0]), _decode(raw[2])
    keys = {"version", "run_id", "phase", "reservation_sha256", "execution_elapsed_seconds",
            "charged_seconds", "remaining_seconds", "reserved_epochs", "artifacts", "error_type",
            "publication_authorized"}
    if (os.path.lexists(stage / "response.json") or proof[-1][2]["tree"]["exitcode"] == 0
            or type(terminal) is not dict or set(terminal) != keys or type(reserved) is not dict
            or terminal["version"] != "tpe-export-terminal-v1" or terminal["run_id"] != root.name
            or terminal["phase"] not in {"exported", "failed", "canceled"} or terminal["publication_authorized"] is not False
            or record["run"].get("tpe_delivery_reservation") != {**reserved, "phase": "executing"}
            or hashlib.sha256(raw[1]).hexdigest() != binding["request_sha256"]):
        raise ValueError("uncommitted export differs from original unreturned execution")
    cancellation = None
    if terminal["phase"] == "exported":
        if terminal["error_type"] is not None:
            raise ValueError("uncommitted successful export cannot contain an error")
    else:
        observation = proof[-1][2].get("export_observation")
        error = terminal["error_type"]
        if (type(observation) is not dict or observation.get("terminal_sha256") != hashlib.sha256(raw[0]).hexdigest()
                or type(error) is not str or not error.isidentifier() or len(error) > 200
                or (error == "CancellationRequested") != (terminal["phase"] == "canceled")):
            raise ValueError("uncommitted failure lacks its original sealed terminal observation")
        if terminal["phase"] == "canceled":
            from dsnnml.service.tpe_cancellation import _binding as cancel_binding
            from dsnnml.service.tpe_cancellation import _load
            from dsnnml.service.tpe_journal import _bytes

            path, expected = cancel_binding(root.parent, record)
            cancellation = _load(root / "cancel-request.json", expected)
            if (path != root or observation.get("cancellation_sha256") != hashlib.sha256(_bytes(cancellation)).hexdigest()
                    or _read(root / "cancel-request.json") != _bytes(cancellation)):
                raise ValueError("uncommitted cancellation differs from the original stopped request")
    number = reserved["selection"]["selected_trial"]
    expected = {"model": f"tpe-delivery/trial-{number:03d}/onnx/blackbox_step.onnx",
                "checkpoint": f"tpe-delivery/trial-{number:03d}/cnn/cnn_field.pt",
                "report": "tpe-delivery/report.json", "base_card": "tpe-delivery/card.json"}
    if terminal["phase"] != "exported":
        expected = {}
    artifacts = terminal["artifacts"]
    if type(artifacts) is not dict or set(artifacts) != set(expected):
        raise ValueError("uncommitted export artifact manifest differs")
    for name, item in artifacts.items():
        if type(item) is not dict or set(item) != {"path", "sha256"} or item["path"] != expected[name]:
            raise ValueError("uncommitted export artifact path differs")
        path = root / item["path"]
        if (path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size > 1024 ** 3
                or sha256_file(path) != item["sha256"]):
            raise ValueError("uncommitted export artifact bytes differ")
    if ([_read(path) for path in paths] != raw or os.path.lexists(stage / "response.json")
            or _training_handoff(root, binding, names=names) != proof):
        raise ValueError("uncommitted export original evidence changed")
    return proof, tuple(raw), cancellation


def inspect_export_replica_stop(repository, jobs_root, run_id):
    """Prove stopped cost before copying an already committed failed Run.

    Only the exact pinned old replica may differ. This is not numerical restore
    or recovery admission: normal full history is still revalidated afterwards.
    """
    from dsnnml.service import tpe_selection_supervision as selection
    from dsnnml.service.node_runner import NodeExecutionResult
    from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
    from dsnnml.service.tpe_delivery_authority import (
        capture_delivery_authorities,
        check_delivery_authorities,
    )
    from dsnnml.service.tpe_export_supervision import (
        _export_binding,
        inspect_export_stopped,
        load_export_reservation,
    )
    from dsnnml.service.tpe_journal import _bytes

    before = repository.get_run_with_order(run_id)
    if (not sys.platform.startswith("linux") or before["run"].get("status") not in {"failed", "canceled"}
            or before["run"].get("internal_execution_contract") != CONTRACT or before["run"].get("device") != "cpu"):
        raise ValueError("export replica requires its committed Linux scalar CPU failure")
    authorities = capture_delivery_authorities(repository, before)
    root = Path(jobs_root).absolute() / run_id
    entry = selection.inspect_selection_delivery_closure(root, before, authorities, _pending_replica=True)
    run, order = before["run"], before["order"]
    phase = run.get("tpe_export_settlement", {}).get("phase")
    if phase not in {"interrupted", "failed", "canceled", "commit_uncertain"}:
        raise ValueError("export replica requires stopped failed/canceled export accounting")
    returned = phase in {"failed", "canceled"}
    uncommitted = phase == "commit_uncertain"
    request = selection._request_for(root, order)
    reserved = load_export_reservation(repository, request, order)
    _, binding = _export_binding(request, order, reserved)
    names = (("tpe-supervised-exit.json",) if run["attempt"] == 1 else
             ("tpe-retry-verification-exit.json", "tpe-retry-preparation-exit.json", "tpe-retry-supervised-exit.json"))
    names = (*names, "tpe-selection-exit.json", "tpe-export-supervised-exit.json")
    def handoff():
        if returned:
            return _returned_export_handoff(root, binding, before, names, _allow_current_owner=True)
        if uncommitted:
            return _uncommitted_export_handoff(root, binding, before, names)
        return _training_handoff(root, binding, names=names)

    observed = handoff()
    proof = observed[0] if returned or uncommitted else observed
    stage = root / ".linux-tpe-stages" / _digest(binding)
    if not (returned or uncommitted) and (os.path.lexists(stage / "response.json") or os.path.lexists(root / "tpe-delivery/terminal.json")
                         or proof[-1][2]["tree"]["exitcode"] == 0):
        raise ValueError("export replica cannot reinterpret a returned export")
    paths = (*selection._paths(root), root / "tpe-selection-export-budget.json", root / "tpe-delivery/reservation.json")
    raw = [_read(path) for path in paths]
    baseline, start, receipt, budget, consumed = [_decode(value) for value in raw]
    _, selected_binding = selection._selection_binding(request, order, baseline)
    current = {key: value for key, value in entry["before_run"].items()
               if key not in (selection.FIELD, selection.BILL, "tpe_export_settlement")}
    if (raw[0] != _bytes(baseline) or raw[1] != _bytes(selected_binding) or start != selected_binding
            or baseline["authorities"] != [*authorities[:-1], {"order": order, "run": current}]
            or receipt != proof[-2][0] or receipt["binding"] != selected_binding
            or consumed != reserved or raw[3] != _bytes(budget)):
        raise ValueError("export replica changed original selection or ancestor binding")
    response_path = root / ".linux-tpe-stages" / _digest(selected_binding) / "response.json"
    response_raw = _read(response_path)
    response = _decode(response_raw)
    if (type(response) is not dict or set(response) != {"schema_version", "request_id", "status", "result"}
            or response["schema_version"] != "1.0" or response["request_id"] != selected_binding["request_id"]
            or response["status"] != "succeeded"
            or NodeExecutionResult.from_transport_dict(response["result"]).outputs != reserved):
        raise ValueError("export replica lost original selected response")
    def digest(value):
        return hashlib.sha256(_bytes(value)).hexdigest()
    response_sha = hashlib.sha256(response_raw).hexdigest()
    source, stopped = baseline["source"], receipt["stopped"]
    upper = stopped["elapsed_seconds"]
    if (not all(_seconds(source[key]) for key in ("charged_seconds", "remaining_seconds"))
            or not _seconds(upper) or upper >= source["remaining_seconds"]
            or upper < reserved["verification_elapsed_seconds"] or reserved["source"] != source
            or proof[-2][2]["response_sha256"] != response_sha):
        raise ValueError("export replica changed selected stop or cumulative budget")
    selected_bill = {"version": "tpe-selection-settlement-v1", "run_id": run_id, "phase": "selected",
        "source_identity": source["identity"], "source_sha256": digest(source),
        "baseline_sha256": digest(baseline), "stopped_receipt_sha256": hashlib.sha256(raw[2]).hexdigest(),
        "stage_prefix_sha256": digest(proof[:-1]), "response_sha256": response_sha,
        "reservation_sha256": digest(reserved), "supervised_elapsed_seconds": upper,
        "charged_seconds": source["charged_seconds"] + upper, "remaining_seconds": source["remaining_seconds"] - upper,
        "reserved_epochs": source["reserved_epochs"], "time_budget_exhausted": False,
        "exitcode": 0, "timed_out": False, "settlement_performed": True, "recovery_authorized": False}
    original = [*authorities[:-1], {"order": order, "run": {**current, selection.FIELD: reserved, selection.BILL: selected_bill}}]
    expected_budget = {"version": "tpe-selection-export-budget-v1", "run_id": run_id,
        "source_identity": selected_bill["source_identity"], "authority_sha256": digest(original),
        "selection_bill_sha256": digest(selected_bill), "reservation_sha256": digest(reserved),
        "response_sha256": response_sha, "baseline_sha256": digest(baseline),
        "stopped_receipt_sha256": selected_bill["stopped_receipt_sha256"],
        **{key: selected_bill[key] for key in ("charged_seconds", "remaining_seconds", "reserved_epochs")}, "export_authorized": False}
    export_stop = inspect_export_stopped(request, order, reserved)
    elapsed = export_stop["elapsed_seconds_upper_bound"]
    expected_bill = {"version": "tpe-interrupted-export-evidence-v1", "run_id": run_id, "phase": "interrupted",
        "identity": source["identity"], "reservation_sha256": digest(reserved),
        "start_sha256": hashlib.sha256(raw[4]).hexdigest(), "terminal_sha256": None,
        "stopped_receipt_sha256": export_stop["receipt_sha256"], "exitcode": export_stop["exitcode"],
        "artifacts": None, "execution_seconds_observed": None, "execution_seconds_upper_bound": elapsed,
        "charged_seconds": budget["charged_seconds"] + elapsed,
        "remaining_seconds": max(0., budget["remaining_seconds"] - elapsed),
        "reserved_epochs": reserved["reserved_epochs"], "settlement_performed": True, "publication_authorized": False,
        "pending_checks": ["selected_checkpoint_numerical_restore", "separate_delivery_recovery_admission"]}
    if returned or uncommitted:
        terminal_raw = observed[1][0]
        terminal = _decode(terminal_raw)
        duration = terminal["execution_elapsed_seconds"]
        if ((not uncommitted and terminal["phase"] != phase) or terminal["reservation_sha256"] != digest(reserved)
                or not all(_seconds(terminal[key]) for key in ("execution_elapsed_seconds", "charged_seconds", "remaining_seconds"))
                or terminal["charged_seconds"] != budget["charged_seconds"] + duration
                or terminal["remaining_seconds"] != max(0., budget["remaining_seconds"] - duration)
                or type(terminal["reserved_epochs"]) is not int or terminal["reserved_epochs"] != reserved["reserved_epochs"]
                or duration > elapsed or (uncommitted and terminal["phase"] == "exported" and duration >= budget["remaining_seconds"])):
            raise ValueError("export replica changed original terminal accounting")
        expected_bill = {"version": "tpe-export-settlement-evidence-v1", "run_id": run_id,
            "phase": phase, "terminal_phase": terminal["phase"], "identity": source["identity"],
            "reservation_sha256": digest(reserved), "terminal_sha256": hashlib.sha256(terminal_raw).hexdigest(),
            "stopped_receipt_sha256": export_stop["receipt_sha256"], "artifacts": terminal["artifacts"],
            "execution_seconds_observed": duration, "execution_seconds_upper_bound": elapsed,
            "charged_seconds": budget["charged_seconds"] + elapsed,
            "remaining_seconds": max(0., budget["remaining_seconds"] - elapsed),
            "reserved_epochs": reserved["reserved_epochs"], "settlement_performed": True, "publication_authorized": False}
    if (run[selection.BILL] != selected_bill or budget != expected_budget
            or run["tpe_export_settlement"] != expected_bill):
        raise ValueError("export replica differs from original cumulative accounting")
    check_delivery_authorities(repository, authorities)
    if (repository.get_run_with_order(run_id) != before or [_read(path) for path in paths] != raw
            or _read(response_path) != response_raw or handoff() != observed
            or load_export_reservation(repository, request, order) != reserved
            or inspect_export_stopped(request, order, reserved) != export_stop
            or selection.inspect_selection_delivery_closure(root, before, authorities, _pending_replica=True) != entry):
        raise ValueError("export replica original proof changed")


def inspect_closed_root_source(repository, jobs_root, run_id, identity, *, cancellation_token=None):
    """Read a committed owner-loss closure, without fabricating a worker terminal.

    This proves source accounting only. The normal numerical plan/import and
    transactional reservation must still prove checkpoints and replay budget.
    """
    import hashlib

    from dsnnml.service.tpe_attempt_evidence import inspect_interrupted_tpe_attempt
    from dsnnml.service.tpe_failure import inspect_closed_root_training_interruption
    from dsnnml.service.tpe_failure_completion import _digest as closure_digest
    from dsnnml.service.tpe_failure_completion import _final
    from dsnnml.service.tpe_journal import _bytes
    root = Path(jobs_root).absolute() / run_id
    before = repository.get_run_with_order(run_id)
    compiled = prepare_tpe_order(before["order"], root, run_id)
    context = compiled["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}",
                                   context.envelope, context.runtime)
    _, binding = _binding(request, before["order"])
    closure = root / "tpe-root-interruption-completion"
    paths = (closure / "entry.json", closure / "run.json")
    raw = [process._read(path, 8 * 1024 * 1024) for path in paths]
    entry = process._json(paths[0])
    if (type(entry) is not dict or set(entry) != {"version", "run_id", "before_run", "evidence", "order_sha256",
                      "status_before_sha256", "finished_at", "error"}
            or entry["version"] != "tpe-failure-completion-v1" or entry["run_id"] != run_id
            or type(entry["before_run"]) is not dict or type(entry["evidence"]) is not dict
            or entry["before_run"].get("status") != "running" or _final(entry) != before["run"]
            or raw[1] != _bytes(before["run"]) or entry["order_sha256"] != closure_digest(before["order"])
            or entry["evidence"]["authority_sha256"] != closure_digest(
                [{"order": before["order"], "run": entry["before_run"]}])):
        raise ValueError("interrupted source lacks its original committed closure")
    stopped = _stopped_root(root, binding, request, before["order"])
    closed = inspect_closed_root_training_interruption(repository, jobs_root, run_id,
                                                       cancellation_token=cancellation_token)
    if {k: v for k, v in closed.items() if k != "authority_sha256"} != {
            k: v for k, v in entry["evidence"].items() if k != "authority_sha256"}:
        raise ValueError("interrupted source differs from committed stopped accounting")
    journal = inspect_interrupted_tpe_attempt(root / "tpe", identity, run_id,
                                             cancellation_token=cancellation_token)
    if (repository.get_run_with_order(run_id) != before
            or [process._read(path, 8 * 1024 * 1024) for path in paths] != raw
            or _stopped_root(root, binding, request, before["order"]) != stopped):
        raise ValueError("interrupted source changed during historical inspection")
    limit, epochs = compiled["timeout_seconds"], compiled["max_reserved_epochs"]
    return {**journal, "identity": identity, "phase": "failed", "source_terminal_phase": "interrupted",
            "source_kind": "supervised_root_interruption", "source_run_id": run_id,
            "evidence_status": "verified", "terminal_sha256": None,
            "closure_sha256": hashlib.sha256(raw[0]).hexdigest(),
            "stopped_receipt_sha256": stopped[1]["receipt_sha256"],
            "charged_seconds": closed["charged_seconds"], "remaining_seconds": closed["remaining_seconds"],
            "remaining_epochs": epochs - journal["reserved_epochs"],
            "time_budget_exhausted": closed["charged_seconds"] >= limit,
            "epoch_budget_fully_reserved": journal["reserved_epochs"] == epochs,
            "tree_exit_status": stopped[1]["tree_exit_status"], "recovery_authorized": False}


def _training_handoff(root, binding, *, names=("tpe-retry-verification-exit.json",
                       "tpe-retry-preparation-exit.json", "tpe-retry-supervised-exit.json"),
                       _sealed=False, _owner_stopped=True, _following=()):
    """Read an exact stage prefix under one original owner, never infer gaps."""
    if not _owner_stopped and not _sealed:
        raise ValueError("only completed historical stages may retain a live service owner")
    directory = root / ".linux-tpe-stages"
    # Only callers that separately bind exact later stage identities may read
    # an earlier completed prefix while those stages execute. Unknown entries
    # remain an error; this never approves a later stop or its numerical work.
    if _following and (not _sealed or _owner_stopped):
        raise ValueError("following stages require a sealed historical prefix")
    following = {directory / _digest(value) for value in _following}
    entries = [path for path in directory.iterdir() if path not in following]
    if len(entries) != len(names):
        raise ValueError("training takeover has missing or later stage evidence")
    records = {}
    for stage in entries:
        marker = process._json(stage / "recorded.json", 8192)
        name = marker.get("receipt_name")
        if name not in names or name in records:
            raise ValueError("training takeover has ambiguous stage receipts")
        candidate = process._json(root / name)
        if type(candidate) is not dict or type(candidate.get("binding")) is not dict:
            raise ValueError("training takeover has invalid formal evidence")
        receipt = read_formal(root, candidate["binding"], name)
        if stage != directory / _digest(receipt["binding"]):
            raise ValueError("training takeover stage directory differs")
        captured = process._json(stage / "binding.json")
        raw = process._json(stage / "stopped.json")
        records[name] = (receipt, captured, raw)
    ordered = [records[name] for name in names]
    owner = ordered[-1][0]["stopped"]["linux"]["launch"]["owner"]
    last_stop = 0
    for index, (receipt, captured, raw) in enumerate(ordered):
        launch = receipt["stopped"]["linux"]["launch"]
        if (launch["owner"] != owner or launch["started_ns"] < last_stop
                or (index < len(names) - 1 and (raw["reason"] != "completed" or raw["tree"]["exitcode"] != 0))):
            raise ValueError("training takeover lacks one ordered original owner")
        last_stop = raw["stopped_ns"]
        for identity in ((owner, captured["guardian"]) if _owner_stopped else (captured["guardian"],)):
            if observe_pod_process(identity["identity"], expected_sha256=identity["sha256"])["status"] != "stopped":
                raise ValueError("training takeover owner or guardian stop unproven")
    if (ordered[-1][0]["binding"] != binding
            or ordered[-1][2]["reason"] != ("completed" if _sealed else "owner_lost")
            or (_sealed and ordered[-1][2]["tree"]["exitcode"] != 0)):
        raise ValueError("training takeover differs from interrupted prepared execution")
    return ordered


def _returned_training_failure_handoff(root, binding, *, historical=False, terminal_sha256=None):
    """Prove a returned failure, not success; historical reads never take ownership."""
    proof = _training_handoff(root, binding, _sealed=True, _owner_stopped=not historical)
    directory = root / ".linux-tpe-stages" / _digest(binding)
    response = process._json(directory / "response.json", 16 * 1024 * 1024)
    terminal_raw = process._read(root / "tpe/retry-terminal.json", 8 * 1024 * 1024)
    terminal = process._json(root / "tpe/retry-terminal.json")
    if (type(response) is not dict or set(response) != {"schema_version", "request_id", "status", "error"}
            or response["schema_version"] != "1.0" or response["request_id"] != binding["request_id"]
            or response["status"] != "failed" or type(response["error"]) is not str
            or type(terminal) is not dict or terminal.get("phase") != "failed"
            or type(terminal.get("error_type")) is not str or terminal["error_type"] == "CancellationRequested"
            # The node boundary may wrap the original error as NodeExecutionError;
            # text is diagnostic, never a second machine-readable error identity.
            or not response["error"].strip()
            or (terminal_sha256 is not None and hashlib.sha256(terminal_raw).hexdigest() != terminal_sha256)):
        raise ValueError("returned training failure lacks its original matching failed response")
    if (process._read(root / "tpe/retry-terminal.json", 8 * 1024 * 1024) != terminal_raw
            or _training_handoff(root, binding, _sealed=True, _owner_stopped=not historical) != proof):
        raise ValueError("returned training failure changed during inspection")
    return proof, terminal_raw, response


def inspect_sealed_preparation_handoff(root, binding, stage):
    """Prove an original stopped owner and exact completed prefix, not absence alone."""
    from dsnnml.service.tpe_stage_cancellation import (
        require_import_unstarted,
        require_training_unstarted,
    )

    if not sys.platform.startswith("linux") or stage not in {"verification", "preparation"}:
        raise ValueError("sealed preparation handoff requires its explicit Linux stage")
    require_unstarted = require_import_unstarted if stage == "verification" else require_training_unstarted
    require_unstarted(root)
    names = ("tpe-retry-verification-exit.json",)
    if stage == "preparation":
        names += ("tpe-retry-preparation-exit.json",)
    proof = _training_handoff(root, binding, names=names, _sealed=True)
    require_unstarted(root)
    return proof


def reconcile_preparation_interruption(repository, jobs_root, run_id, *, stage):
    """Settle an explicit stopped preparation stage; never reserve or import."""
    from dsnnml.service.tpe_attempt_evidence import _decode, _read
    from dsnnml.service.tpe_cancellation import DurableTPECancellation
    from dsnnml.service.tpe_failure_completion import close_training_retry_failure
    from dsnnml.service.tpe_retry_preparation_supervision import (
        SETTLEMENT,
        SUCCESS,
        _paths,
        _stage_binding,
        settle_retry_preparation_failure,
    )
    from dsnnml.service.tpe_retry_reservation import FIELD

    if stage not in {"verification", "preparation"}:
        raise ValueError("takeover requires an explicit verification or preparation stage")
    before = repository.get_run_with_order(run_id)
    run = before["run"]
    reservation = run.get(FIELD)
    ledger = run.get(SUCCESS)
    sealed = isinstance(ledger, dict) and stage in ledger
    allowed = {SETTLEMENT, FIELD} | ({SUCCESS} if stage == "preparation" or sealed else set())
    unclaimed = ((stage == "verification" and FIELD not in run)
                 or (stage == "preparation" and isinstance(reservation, dict) and reservation.get("phase") == "reserved"))
    failed = isinstance(reservation, dict) and reservation.get("phase") == stage + "_failed"
    committed = isinstance(reservation, dict) and reservation.get("phase") == (
        "reserved" if stage == "verification" else "prepared")
    phase = "verifying" if stage == "verification" else "preparing"
    if (not sys.platform.startswith("linux") or run.get("status") != "running"
            or run.get("internal_execution_contract") != CONTRACT or not run.get("source_job_id")
            or any(k.startswith("tpe_") and k not in allowed for k in run)
            or (not unclaimed and not failed and not committed
                and (not isinstance(reservation, dict) or reservation.get("phase") != phase))):
        raise ValueError("preparation takeover requires its exact interrupted scalar stage")
    if failed and reservation.get("error_type") == "CancellationRequested":
        raise ValueError("recorded cancellation requires its separate stopped lifecycle")
    if sealed and not committed:
        raise ValueError("sealed handoff requires its unchanged committed result")
    mode = ("sealed_unstarted" if sealed else "unclaimed" if unclaimed else "failed" if failed else
            "committed_unconfirmed" if committed else "interrupted")
    root = Path(jobs_root).absolute() / run_id
    context = prepare_tpe_order(before["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}",
                                  context.envelope, context.runtime)
    baseline_path = _paths(root, stage)[0]
    raw_baseline = _read(baseline_path)
    baseline = _decode(raw_baseline)
    _, binding = _stage_binding(request, before["order"], baseline, stage)
    names = ("tpe-retry-verification-exit.json",)
    if stage == "preparation":
        names += ("tpe-retry-preparation-exit.json",)
    def observe():
        return (inspect_sealed_preparation_handoff(root, binding, stage) if sealed else
                _training_handoff(root, binding, names=names))

    original = observe()
    token = DurableTPECancellation(repository, jobs_root, run_id)

    def recheck():
        if token.is_requested:
            raise ValueError("requested cancellation requires its separate stopped lifecycle")
        if (_read(baseline_path) != raw_baseline
                or observe() != original):
            raise ValueError("preparation handoff changed before transaction commit")

    recheck()
    settle_retry_preparation_failure(repository, request, before["order"], baseline,
        stage=stage, mode=mode, _precommit_check=recheck)
    return close_training_retry_failure(repository, jobs_root, run_id,
        error=f"Linux original owner exited; guardian proved stopped {stage}",
        _precommit_check=recheck)[0]


def reconcile_training_interruption(repository, jobs_root, run_id):
    """Settle/close an interrupted child; never import, train or grant retry."""
    from dsnnml.service.tpe_attempt_evidence import _decode
    from dsnnml.service.tpe_cancellation import DurableTPECancellation
    from dsnnml.service.tpe_failure_completion import close_training_retry_failure
    from dsnnml.service.tpe_retry_reservation import FIELD
    from dsnnml.service.tpe_retry_supervision import (
        _retry_binding,
        load_retry_prepared,
        settle_retry_supervision,
    )
    before = repository.get_run_with_order(run_id)
    run = before["run"]
    phase = run.get(FIELD, {}).get("phase")
    from dsnnml.service.linux_tpe_preexport import reconcile_preexport_interruption

    if phase == "trials_completed":
        return reconcile_preexport_interruption(repository, jobs_root, run_id)
    if (not sys.platform.startswith("linux") or run.get("status") != "running"
            or run.get("internal_execution_contract") != CONTRACT or not run.get("source_job_id")
            or phase not in {"prepared", "executing", "failed"}
            or any(k in run for k in ("tpe_delivery_reservation", "tpe_delivery_recovery",
                                      "tpe_retry_preparation_settlement", "tpe_publication", "tpe_completion"))):
        raise ValueError("training takeover requires its stopped prepared, executing or failed child")
    preclaim = phase == "prepared"
    root = Path(jobs_root).absolute() / run_id
    execution_paths = (root / "tpe/retry-start.json", root / "tpe/retry-terminal.json")

    def execution_snapshot():
        return tuple(process._read(path, 8 * 1024 * 1024) if os.path.lexists(path) else None
                     for path in execution_paths)

    execution_raw = execution_snapshot()
    _, terminal_raw = execution_raw
    if preclaim and any(raw is not None for raw in execution_raw):
        raise ValueError("unclaimed training must not have execution markers")
    if phase == "failed" and terminal_raw is None:
        raise ValueError("committed training failure requires its original terminal")
    if terminal_raw is not None:
        terminal = _decode(terminal_raw)
        if (not isinstance(terminal, dict) or terminal.get("phase") == "canceled"
                or terminal.get("error_type") == "CancellationRequested"):
            raise ValueError("canceled or invalid terminal requires its separate stopped lifecycle")
    context = prepare_tpe_order(before["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}",
                                   context.envelope, context.runtime)
    prepared = load_retry_prepared(repository, request, before["order"])
    _, binding = _retry_binding(request, before["order"], prepared)
    returned = phase == "failed" and process._json(
        root / ".linux-tpe-stages" / _digest(binding) / "stopped.json")["reason"] == "completed"

    def observe():
        return (_returned_training_failure_handoff(root, binding) if returned else
                _training_handoff(root, binding))

    original = observe()
    token = DurableTPECancellation(repository, jobs_root, run_id)

    def recheck():
        if token.is_requested:
            raise ValueError("requested cancellation requires its separate stopped lifecycle")
        if observe() != original or execution_snapshot() != execution_raw:
            raise ValueError("training handoff changed before transaction commit")

    recheck()
    settle_retry_supervision(repository, request, before["order"], prepared,
                             preclaim=preclaim, interrupted=phase == "executing" and terminal_raw is None,
                             uncommitted=phase == "executing" and terminal_raw is not None,
                             _precommit_check=recheck)
    return close_training_retry_failure(repository, jobs_root, run_id,
        error="Linux original owner exited; guardian proved stopped training retry",
        _precommit_check=recheck)[0]


def inspect_closed_training_handoff(repository, root, request, order, prepared, report, *, cancellation_token=None):
    """Reprove an owner-loss child's original handoff and committed closure.

    Other stop reasons keep their existing stage-specific historical inspector.
    This adds no recovery grant and never constructs missing legacy evidence.
    """
    from dsnnml.service.tpe_retry_supervision import _retry_binding

    _, binding = _retry_binding(request, order, prepared)
    return _inspect_closed_handoff(repository, root, order, binding, report,
        stage="training", bill_field="tpe_supervised_settlement",
        names=("tpe-retry-verification-exit.json", "tpe-retry-preparation-exit.json",
               "tpe-retry-supervised-exit.json"), cancellation_token=cancellation_token)


def inspect_closed_preparation_handoff(repository, root, request, order, baseline, report, *, cancellation_token=None):
    """Reprove the original stage prefix and closure of an owner-loss source."""
    from dsnnml.service.tpe_retry_preparation_supervision import SETTLEMENT, _stage_binding

    stage = report["stage"]
    _, binding = _stage_binding(request, order, baseline, stage)
    names = ("tpe-retry-verification-exit.json",)
    if stage == "preparation":
        names += ("tpe-retry-preparation-exit.json",)
    return _inspect_closed_handoff(repository, root, order, binding, report,
        stage=stage, bill_field=SETTLEMENT, names=names, cancellation_token=cancellation_token)


def _inspect_closed_handoff(repository, root, order, binding, report, *, stage, bill_field, names, cancellation_token):
    """Validate already-inspected accounting against immutable original closure."""
    from dsnnml.service.tpe_delivery_authority import (
        capture_delivery_authorities,
        check_delivery_authorities,
    )
    from dsnnml.service.tpe_delivery_preparation_supervision import _closed_stage_status
    from dsnnml.service.tpe_failure import _failure_summary
    from dsnnml.service.tpe_failure_completion import _digest as closure_digest
    from dsnnml.service.tpe_failure_completion import _final
    from dsnnml.service.tpe_journal import _bytes
    raw_stop = process._json(root / ".linux-tpe-stages" / _digest(binding) / "stopped.json")
    sealed = report.get("phase") == "sealed_unstarted"
    returned = stage == "training" and report.get("phase") == "failed" and raw_stop["reason"] == "completed"
    if raw_stop["reason"] != "owner_lost" and not sealed and not returned:
        return
    before = repository.get_run_with_order(root.name)
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token)
    def observe():
        if returned:
            return _returned_training_failure_handoff(root, binding, historical=True,
                                                       terminal_sha256=report["terminal_sha256"])
        return (inspect_sealed_preparation_handoff(root, binding, stage) if sealed else
                _training_handoff(root, binding, names=names))

    original = observe()
    directory = root / "tpe-failure-completion"
    paths = (directory / "entry.json", directory / "run.json")
    raw = [process._read(path, 8 * 1024 * 1024) for path in paths]
    entry = process._json(paths[0])
    if (type(entry) is not dict or set(entry) != {"version", "run_id", "before_run", "evidence", "order_sha256",
                      "status_before_sha256", "finished_at", "error"}
            or entry["version"] != "tpe-failure-completion-v1" or entry["run_id"] != root.name
            or type(entry["before_run"]) is not dict or type(entry["evidence"]) is not dict
            or entry["before_run"].get("status") != "running" or _final(entry) != before["run"]
            or raw[1] != _bytes(before["run"]) or entry["order_sha256"] != closure_digest(order)
            or entry["evidence"]["authority_sha256"] != closure_digest(
                (*authorities[:-1], {"order": order, "run": entry["before_run"]}))):
        raise ValueError("interrupted training source lacks its original committed closure")
    # The caller just revalidated numerics, imports, journal, cumulative bill
    # and original stop. Reuse that same in-call report, not a cached grant or
    # a second recursive traversal of the entire ancestry. Full byte/authority
    # and handoff rechecks still bracket this read and the caller's operation.
    bill = before["run"].get(bill_field)
    if bill != {**report, "settlement_performed": True}:
        raise ValueError("historical handoff differs from the revalidated report")
    _closed_stage_status(root, before)
    closed = _failure_summary(root.name, stage, bill_field, bill, report, authorities)
    if {k: v for k, v in closed.items() if k != "authority_sha256"} != {
            k: v for k, v in entry["evidence"].items() if k != "authority_sha256"}:
        raise ValueError("interrupted training source differs from committed accounting")
    check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
    if ([process._read(path, 8 * 1024 * 1024) for path in paths] != raw
            or observe() != original):
        raise ValueError("interrupted training handoff changed during historical inspection")
