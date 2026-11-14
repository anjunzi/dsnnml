"""Read-only stopped training evidence for owning lifecycle commits.

This is neither a status writer nor a recovery permit. Delivery failures and
unsettled/unknown process stops need their separate accounting before closure.
"""

import copy
import hashlib
from pathlib import Path

from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.tpe_attempt_evidence import _decode, _read, inspect_tpe_attempt
from dsnnml.service.tpe_cnn_execution import tpe_search_identity
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    prepare_multi_tpe_order,
    prepare_tpe_order,
)
from dsnnml.service.tpe_retry_preparation_supervision import (
    _paths,
    inspect_retry_preparation_failure,
)
from dsnnml.service.tpe_retry_supervision import (
    inspect_interrupted_retry,
    inspect_multi_interrupted_retry,
    inspect_multi_preclaim_retry,
    inspect_multi_retry_settlement,
    inspect_multi_uncommitted_retry,
    inspect_preclaim_retry,
    inspect_retry_settlement,
    inspect_uncommitted_retry,
    load_multi_retry_prepared,
    load_retry_prepared,
)
from dsnnml.service.tpe_supervision import inspect_multi_tpe_stopped, inspect_tpe_stopped


def inspect_root_training_failure(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect_root_failure(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=False)


def inspect_closed_root_training_failure(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect_root_failure(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=True)


def inspect_root_training_cancellation(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect_root_failure(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=False, outcome="canceled")


def inspect_closed_root_training_cancellation(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect_root_failure(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=True, outcome="canceled")


def inspect_root_training_interruption(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect_root_failure(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=False, interrupted=True)


def inspect_closed_root_training_interruption(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect_root_failure(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=True, interrupted=True)


def inspect_multi_root_training_failure(repository, jobs_root, run_id, *, mode="failed", closed=False,
                                        cancellation_token=None):
    """Explicit vector-root stopped outcome, not a retry authorization."""
    if mode not in {"failed", "canceled", "interrupted"} or type(closed) is not bool:
        raise ValueError("multi root failure requires an explicit mode and boolean closed state")
    return _inspect_root_failure(repository, jobs_root, run_id, cancellation_token=cancellation_token,
        closed=closed, outcome="canceled" if mode == "canceled" else "failed",
        interrupted=mode == "interrupted", _multi=True)


def _inspect_root_failure(repository, jobs_root, run_id, *, cancellation_token, closed, outcome="failed",
                          interrupted=False, _multi=False):
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                               _contract=MULTI_CONTRACT if _multi else CONTRACT)
    run = before["run"]
    if (len(authorities) != 1 or run.get("status") != (outcome if closed else "running")
            or run.get("job_id") != run_id or any(key.startswith("tpe_") for key in run)):
        raise ValueError("root training failure requires its actual original lifecycle without later stages")
    root = Path(jobs_root).absolute() / run_id
    if root.resolve(strict=True) != root:
        raise ValueError("root failure workspace redirected")
    raw_order, raw_status = _read(root / "order.json"), _read(root / "status.json")
    replica = _decode(raw_status)
    keys = ("job_id", "order_id", "status", "device", "source_job_id", "root_job_id", "attempt",
            "internal_execution_contract", "delivery_options")
    if (_decode(raw_order) != before["order"] or not isinstance(replica, dict)
            or any(replica.get(key) != run.get(key) for key in keys)):
        raise ValueError("root failure lifecycle replica differs")
    if closed and outcome == "canceled":
        if (any(not isinstance(run.get(key), str) or not run[key].strip() for key in ("finished_at", "error"))
                or any(replica.get(key) != run.get(key) for key in ("finished_at", "error"))):
            raise ValueError("canceled root lifecycle metadata differs")
    elif closed:
        from dsnnml.service.tpe_delivery_preparation_supervision import _closed_stage_status

        _closed_stage_status(root, before)
    compiled = (prepare_multi_tpe_order if _multi else prepare_tpe_order)(before["order"], root, run_id)
    stop_reader = inspect_multi_tpe_stopped if _multi else inspect_tpe_stopped
    context = compiled["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)

    def observe():
        identity, _ = tpe_search_identity(context, compiled["spec"], compiled["timeout_seconds"], compiled["max_reserved_epochs"])
        if interrupted:
            from dsnnml.service.tpe_attempt_evidence import inspect_interrupted_tpe_attempt

            report = inspect_interrupted_tpe_attempt(root / "tpe", identity, run_id, cancellation_token=cancellation_token)
            stopped = stop_reader(request, before["order"])
            if stopped["exitcode"] == 0 and not stopped["timed_out"]:
                raise ValueError("root interruption requires an abnormal supervised stop")
            return report, stopped
        report = inspect_tpe_attempt(root / "tpe", identity, run_id, cancellation_token=cancellation_token)
        stopped = stop_reader(request, before["order"])
        if report["phase"] != outcome or stopped["elapsed_seconds_upper_bound"] < report["charged_seconds"]:
            raise ValueError("root failure needs a failed terminal bounded by owned stop")
        return report, stopped

    report, stopped = observe()
    if observe() != (report, stopped):
        raise ValueError("root failed attempt evidence changed")
    check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
    if _read(root / "order.json") != raw_order or _read(root / "status.json") != raw_status:
        raise ValueError("root failure lifecycle files changed")
    return {"version": "tpe-root-" + ("interruption" if interrupted else "cancellation" if outcome == "canceled" else "failure") + "-evidence-v1",
            "run_id": run_id, "stage": "training", "phase": "interrupted" if interrupted else outcome,
            "bill_field": None, "bill_sha256": hashlib.sha256(_bytes([report, stopped])).hexdigest(),
            "authority_sha256": hashlib.sha256(_bytes(authorities)).hexdigest(),
            "charged_seconds": stopped["elapsed_seconds_upper_bound"],
            "remaining_seconds": max(0., compiled["timeout_seconds"] - stopped["elapsed_seconds_upper_bound"]),
            "reserved_epochs": report["reserved_epochs"], "closure_authorized": False,
            "recovery_authorized": False, "writes_performed": False}


def inspect_training_retry_failure(repository, jobs_root, run_id, *, cancellation_token=None):
    """Reprove the latest protected failed preparation/execution bill, read-only."""
    return _inspect_failure(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=False)


def inspect_closed_training_retry_failure(repository, jobs_root, run_id, *, cancellation_token=None):
    """Revalidate actual failed lifecycle and its stopped bill, without repair."""
    return _inspect_failure(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=True)


def inspect_training_retry_cancellation(repository, jobs_root, run_id, *, cancellation_token=None):
    """Revalidate a canceled execution bill before the owner closes the Run."""
    return _inspect_failure(repository, jobs_root, run_id, cancellation_token=cancellation_token,
                            closed=False, outcome="canceled")


def inspect_closed_training_retry_cancellation(repository, jobs_root, run_id, *, cancellation_token=None):
    """Read actual canceled history without rewriting it as failed or running."""
    return _inspect_failure(repository, jobs_root, run_id, cancellation_token=cancellation_token,
                            closed=True, outcome="canceled")


def inspect_multi_training_retry_failure(repository, jobs_root, run_id, *, closed=False, canceled=False, cancellation_token=None):
    """Prove vector training failure/cancellation against its actual lifecycle."""
    if type(closed) is not bool or type(canceled) is not bool:
        raise ValueError("vector failure lifecycle flags must be booleans")
    return _inspect_failure(repository, jobs_root, run_id, cancellation_token=cancellation_token,
                              closed=closed, outcome="canceled" if canceled else "failed", _multi=True)


def _inspect_failure(repository, jobs_root, run_id, *, cancellation_token, closed, outcome="failed", _multi=False):
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before.get("run", {}) if isinstance(before, dict) else {}
    if (run.get("status") != (outcome if closed else "running") or run.get("job_id") != run_id
            or run.get("internal_execution_contract") != (MULTI_CONTRACT if _multi else CONTRACT)
            or any(key in run for key in ("tpe_delivery_reservation", "tpe_delivery_recovery", "tpe_completion",
                                         "tpe_export_settlement", "tpe_publication", "tpe_publication_settlement"))):
        raise ValueError("failure inspection requires a running training retry without later delivery")
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                               _contract=MULTI_CONTRACT if _multi else CONTRACT)
    if len(authorities) < 2:
        raise ValueError("training failure requires a registered retry")
    root = Path(jobs_root).absolute() / run_id
    if root.resolve(strict=True) != root:
        raise ValueError("failure workspace is redirected")
    raw_order, raw_status = _read(root / "order.json"), _read(root / "status.json")
    replica = _decode(raw_status)
    keys = ("job_id", "order_id", "status", "device", "source_job_id", "root_job_id", "attempt",
            "internal_execution_contract", "delivery_options")
    if (_decode(raw_order) != before["order"] or not isinstance(replica, dict)
            or any(replica.get(key) != run.get(key) for key in keys)):
        raise ValueError("failure lifecycle replica differs from actual running authority")
    if closed:
        from dsnnml.service.tpe_delivery_preparation_supervision import _closed_stage_status

        _closed_stage_status(root, before, status=outcome)
    fields = [key for key in ("tpe_retry_preparation_settlement", "tpe_supervised_settlement") if key in run]
    if len(fields) != 1:
        raise ValueError("failure inspection requires exactly one latest settled failure bill")
    field, bill = fields[0], run[fields[0]]
    preparation_cancel = (field == "tpe_retry_preparation_settlement" and isinstance(bill, dict)
                          and bill.get("phase") == "failed" and bill.get("error_type") == "CancellationRequested")
    if outcome == "failed" and preparation_cancel:
        raise ValueError("canceled preparation requires its separate canceled lifecycle")
    if outcome == "canceled" and not preparation_cancel and (field != "tpe_supervised_settlement"
            or not isinstance(bill, dict) or bill.get("phase") != "canceled"):
        raise ValueError("cancellation requires a protected canceled training bill")
    if (not isinstance(bill, dict) or bill.get("settlement_performed") is not True
            or bill.get("recovery_authorized") is not False):
        raise ValueError("failure bill is not protected settled evidence")
    context = (prepare_multi_tpe_order if _multi else prepare_tpe_order)(before["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    if field == "tpe_retry_preparation_settlement":
        stage = bill.get("stage")
        if stage not in {"verification", "preparation"}:
            raise ValueError("failure bill has an unsupported preparation stage")
        baseline = _decode(_read(_paths(root, stage)[0]))
        report = inspect_retry_preparation_failure(repository, request, before["order"], baseline,
            stage=stage, mode=bill.get("phase"), cancellation_token=cancellation_token, _historical=closed,
            _closed_status=outcome if closed else "failed", _multi=_multi)
    else:
        stage = "training"
        inspectors = ({"failed": inspect_multi_retry_settlement, "canceled": inspect_multi_retry_settlement,
                      "interrupted": inspect_multi_interrupted_retry, "claimed_unstarted": inspect_multi_interrupted_retry,
                      "commit_uncertain": inspect_multi_uncommitted_retry, "preclaim_stopped": inspect_multi_preclaim_retry}
                     if _multi else {"failed": inspect_retry_settlement, "canceled": inspect_retry_settlement,
                     "interrupted": inspect_interrupted_retry, "claimed_unstarted": inspect_interrupted_retry,
                     "commit_uncertain": inspect_uncommitted_retry, "preclaim_stopped": inspect_preclaim_retry})
        inspector = inspectors.get(bill.get("phase"))
        if inspector is None:
            raise ValueError("completed training is not a failed training bill")
        loader = load_multi_retry_prepared if _multi else load_retry_prepared
        report = inspector(repository, request, before["order"], loader(repository, request, before["order"]),
                           cancellation_token=cancellation_token)
    if _bytes({**report, "settlement_performed": True}) != _bytes(bill):
        raise ValueError("failure bill differs from revalidated stopped evidence")
    check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
    if _read(root / "order.json") != raw_order or _read(root / "status.json") != raw_status:
        raise ValueError("failure lifecycle files changed during inspection")
    return _failure_summary(run_id, stage, field, bill, report, authorities,
                            outcome=outcome, preparation_cancel=preparation_cancel)


def _failure_summary(run_id, stage, field, bill, report, authorities, *, outcome="failed", preparation_cancel=False):
    """Describe an already verified report; no proof, cache or authority grant."""
    version = "tpe-training-cancellation-evidence-v1" if outcome == "canceled" else "tpe-training-failure-evidence-v1"
    return {"version": version, "run_id": run_id, "stage": stage,
            "phase": "canceled" if preparation_cancel else report["phase"], "bill_field": field, "bill_sha256": hashlib.sha256(_bytes(bill)).hexdigest(),
            "authority_sha256": hashlib.sha256(_bytes(authorities)).hexdigest(),
            "charged_seconds": report["charged_seconds"], "remaining_seconds": report["remaining_seconds"],
            "reserved_epochs": report["reserved_epochs"], "closure_authorized": False,
            "recovery_authorized": False, "writes_performed": False}
