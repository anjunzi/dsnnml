"""Consume original guardian receipts after owner loss; never launch or mint one.

First qualified restart window: a scalar root interrupted during search. Other
stages remain unresolved until their phase settlement and restart tests qualify.
"""
from pathlib import Path
import sys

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
    request = NodeExecutionRequest("%s:%s:%s" % (run_id, context.stage_id, context.node_id),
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


def inspect_closed_root_source(repository, jobs_root, run_id, identity, *, cancellation_token=None):
    """Read a committed owner-loss closure, without fabricating a worker terminal.

    This proves source accounting only. The normal numerical plan/import and
    transactional reservation must still prove checkpoints and replay budget.
    """
    import hashlib
    from dsnnml.service.tpe_attempt_evidence import inspect_interrupted_tpe_attempt
    from dsnnml.service.tpe_failure import inspect_closed_root_training_interruption
    from dsnnml.service.tpe_failure_completion import _digest as closure_digest, _final
    from dsnnml.service.tpe_journal import _bytes
    root = Path(jobs_root).absolute() / run_id
    before = repository.get_run_with_order(run_id)
    compiled = prepare_tpe_order(before["order"], root, run_id)
    context = compiled["context"]
    request = NodeExecutionRequest("%s:%s:%s" % (run_id, context.stage_id, context.node_id),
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
