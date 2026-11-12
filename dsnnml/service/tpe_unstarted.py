"""Close unused running attempts without claiming an unknown worker stopped."""

import copy
import hashlib
from functools import partial
from pathlib import Path

from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from dsnnml.service.tpe_failure_completion import _close_failure
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    prepare_multi_tpe_order,
    prepare_tpe_order,
)
from dsnnml.service.tpe_stage_cancellation import require_publication_unstarted


def require_first_worker_unstarted(root):
    if any(path.name.startswith("tpe") for path in root.iterdir()):
        raise ValueError("first TPE worker has start intent or execution evidence")
    require_publication_unstarted(root, {})


def _inspect(repository, jobs_root, run_id, *, cancellation_token=None, closed=False, outcome, _multi=False):
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before.get("run", {}) if isinstance(before, dict) else {}
    if (run.get("job_id") != run_id or run.get("status") != (outcome if closed else "running")
            or run.get("device") != "cpu" or run.get("internal_execution_contract") != (MULTI_CONTRACT if _multi else CONTRACT)
            or any(key.startswith("tpe_") for key in run)):
        raise ValueError("unstarted close requires its actual unused lifecycle")
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                               _contract=MULTI_CONTRACT if _multi else CONTRACT)
    root = Path(jobs_root).absolute() / run_id
    if root.resolve(strict=True) != root:
        raise ValueError("unstarted workspace redirected")
    raw_order, raw_status = _read(root / "order.json"), _read(root / "status.json")
    if _decode(raw_order) != before["order"] or _decode(raw_status) != run:
        raise ValueError("unstarted lifecycle replica differs")
    if closed:
        from dsnnml.service.tpe_delivery_preparation_supervision import _closed_stage_status

        _closed_stage_status(root, before, status=outcome)
    require_first_worker_unstarted(root)
    (prepare_multi_tpe_order if _multi else prepare_tpe_order)(before["order"], root, run_id)
    check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
    require_first_worker_unstarted(root)
    if _read(root / "order.json") != raw_order or _read(root / "status.json") != raw_status:
        raise ValueError("unstarted evidence changed")
    return {"version": "tpe-unstarted-closure-evidence-v1", "run_id": run_id, "phase": outcome,
            "authority_sha256": hashlib.sha256(_bytes(authorities)).hexdigest(),
            "execution_started": False, "attempt_charged_seconds": 0., "cumulative_budget_verified": False,
            "recovery_authorized": False, "writes_performed": False}


def close_unstarted_tpe_run(repository, jobs_root, run_id, *, canceled, reason, cancellation_token=None):
    """Trusted owner retires an unused attempt; competing arm uses the same lock."""
    return _close_unstarted(repository, jobs_root, run_id, canceled=canceled, reason=reason,
                            cancellation_token=cancellation_token)


def close_unstarted_multi_tpe_run(repository, jobs_root, run_id, *, canceled, reason, cancellation_token=None):
    """Retire an unused vector attempt, without approving its ancestor budget."""
    return _close_unstarted(repository, jobs_root, run_id, canceled=canceled, reason=reason,
                            cancellation_token=cancellation_token, _multi=True)


def _close_unstarted(repository, jobs_root, run_id, *, canceled, reason, cancellation_token=None, _multi=False):
    if type(canceled) is not bool:
        raise ValueError("unstarted closure requires an explicit outcome")
    outcome = "canceled" if canceled else "failed"
    return _close_failure(repository, jobs_root, run_id, error=reason, cancellation_token=cancellation_token,
        directory_name="unstarted-" + outcome + "-completion", terminal_status=outcome,
        inspect_running=partial(_inspect, outcome=outcome, _multi=_multi),
        inspect_closed=partial(_inspect, outcome=outcome, closed=True, _multi=_multi),
        precommit_check=partial(require_first_worker_unstarted, Path(jobs_root).absolute() / run_id),
        _capture=partial(capture_delivery_authorities, _contract=MULTI_CONTRACT if _multi else CONTRACT))
