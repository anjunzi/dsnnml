"""Read-only reconciliation of stopped root finalization, never recovery permission."""

import copy
import hashlib
import os
import re
from pathlib import Path

from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_completion import _digest, _FrozenCompletionReader, _limit_deadline
from dsnnml.service.tpe_seed_root_completion_verification import (
    ROOT_VERIFICATION_FIELD,
    inspect_root_completion_verification,
)
from dsnnml.service.tpe_seed_root_finalization import (
    ROOT_COMPLETION_FIELD,
    ROOT_FINALIZATION_FIELD,
    _finalization_report,
    load_completed_root_run,
)
from dsnnml.service.tpe_seed_root_finalization_supervision import (
    _evidence_paths,
    inspect_root_finalization_stopped,
)


def _final_files(root):
    directory = root / "seeded-tpe-root-completion"
    if not os.path.lexists(directory):
        return False, {}
    if directory.resolve(strict=True) != directory or not directory.is_dir():
        raise ValueError("root finalization directory redirected")
    names = {p.name for p in directory.iterdir()}
    if not names <= {"card.json", "entry.json", "run.json"}:
        raise ValueError("root finalization has unexpected files")
    files = {}
    for name in sorted(names):
        raw = _read(directory / name)
        files[name] = dict(sha256=hashlib.sha256(raw).hexdigest(), size_bytes=len(raw))
    return True, files


def inspect_root_finalization(repository, jobs_root, run_id, *, cancellation_token=None):
    """Fully reprove source and classify current state without writing anything.

    Parent stop accounting replaces the internal stage sample for observation;
    the two cumulative costs must not be summed. This is not a persisted bill.
    """
    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("root_finalization_inspection_start")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError("root finalization inspection requires safe Run id")
    current = copy.deepcopy(repository.get_run_with_order(run_id))
    if not isinstance(current, dict):
        raise ValueError("root finalization Run missing")
    root = Path(jobs_root).absolute() / run_id
    paths = _evidence_paths(root)
    raws = [_read(p) for p in paths]
    source = _decode(raws[0])
    if not isinstance(source, dict) or set(source) != {"order", "run"} or not isinstance(source["run"], dict):
        raise ValueError("root finalization source invalid")
    if _bytes(current["order"]) != _bytes(source["order"]):
        raise ValueError("root finalization order changed")
    _limit_deadline(token, source["run"], bill_field=ROOT_VERIFICATION_FIELD)
    context = prepare_seeded_tpe_order(source["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    stopped = inspect_root_finalization_stopped(request, source)
    present, files = _final_files(root)
    run, before = current["run"], source["run"]
    bill = before[ROOT_VERIFICATION_FIELD]
    terminal = run.get(ROOT_FINALIZATION_FIELD)
    elapsed = None
    completed = ROOT_COMPLETION_FIELD in run
    if completed:
        phase = "completed"
        proved = load_completed_root_run(repository, jobs_root, run_id, cancellation_token=token)
        if (_bytes(proved["run"]) != _bytes(run)
                or _bytes(run[ROOT_COMPLETION_FIELD]["before_run"]) != _bytes(before)):
            raise ValueError("root finalization completed source differs")
        elapsed = terminal["elapsed_seconds"]
    else:
        expected = {**before, **({ROOT_FINALIZATION_FIELD: terminal} if ROOT_FINALIZATION_FIELD in run else {})}
        if _bytes(run) != _bytes(expected):
            raise ValueError("root finalization current authority differs from source")
        if ROOT_FINALIZATION_FIELD not in run:
            if present:
                raise ValueError("root finalization files exist without claim")
            phase = "preclaim_stopped"
        elif isinstance(terminal, dict) and terminal.get("phase") == "finalizing":
            claim = dict(version="seeded-tpe-root-finalization-v1", phase="finalizing", run_id=run_id,
                         source_bill_sha256=_digest(bill), run_success_authorized=False)
            if _bytes(terminal) != _bytes(claim):
                raise ValueError("root finalization interrupted claim differs")
            phase = "finalization_interrupted"
        elif isinstance(terminal, dict) and terminal.get("phase") in {"failed", "canceled"}:
            phase, elapsed = terminal["phase"], terminal.get("elapsed_seconds")
            if (not _seconds(elapsed) or not isinstance(terminal.get("error_type"), str)
                    or not terminal["error_type"] or type(terminal.get("files_may_exist")) is not bool
                    or terminal["files_may_exist"] != present):
                raise ValueError("root finalization terminal fields invalid")
            expected_terminal = {**_finalization_report(run_id, bill, phase, elapsed),
                                 "error_type": terminal["error_type"], "files_may_exist": present}
            if _bytes(terminal) != _bytes(expected_terminal):
                raise ValueError("root finalization terminal accounting differs")
        else:
            raise ValueError("root finalization terminal phase invalid")
        reader = _FrozenCompletionReader(repository, [current], [source], token)
        verified = inspect_root_completion_verification(reader, jobs_root, run_id, cancellation_token=token)
        if _bytes(verified["settlement"]) != _bytes(bill):
            raise ValueError("root finalization verified source bill changed")
    if elapsed is not None and (not _seconds(elapsed) or elapsed > stopped["elapsed_seconds_upper_bound"]):
        raise ValueError("root finalization internal duration exceeds actual owner stop")
    if (repository.get_run_with_order(run_id) != current or _evidence_paths(root) != paths
            or [_read(p) for p in paths] != raws
            or _final_files(root) != (present, files)
            or inspect_root_finalization_stopped(request, source) != stopped):
        raise ValueError("root finalization evidence changed during inspection")
    token.raise_if_requested("root_finalization_inspection_return")
    return dict(version="seeded-tpe-root-finalization-inspection-v1", run_id=run_id, phase=phase,
        source_authority_sha256=_digest(source), current_authority_sha256=_digest(current),
        completion_committed=completed, observed_internal_elapsed_seconds=elapsed, stopped=stopped,
        files_may_exist=present, files=files, charged_seconds=stopped["charged_seconds"],
        remaining_seconds=stopped["remaining_seconds"], reserved_epochs=stopped["reserved_epochs"],
        time_scope=stopped["time_scope"], settlement_performed=False, recovery_authorized=False,
        run_success_authorized=False)
