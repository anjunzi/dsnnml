"""Single-use owned completion proof and actual-stop accounting, not success."""

import copy
import os
from pathlib import Path

from dsnnml._paths import io_path, plain_path
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionRequest,
    NodeExecutionResult,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline, _publish
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT, prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_authority import capture_seeded_retry_chain
from dsnnml.service.tpe_seed_completion import (
    COMPLETION_FIELD,
    VERIFICATION_FIELD,
    _digest,
    _FrozenCompletionReader,
    _limit_deadline,
    inspect_seeded_completion,
)
from dsnnml.service.tpe_seed_settlement import PUBLICATION_FIELD, PUBLICATION_SETTLEMENT_FIELD
from dsnnml.service.tpe_supervision import _binding, _validate_stop


def _paths(root):
    return {name: root / ("seeded-tpe-completion-" + name + ".json") for name in ("source", "start", "proof", "exit")}


def _claim(binding):
    return dict(version="seeded-tpe-completion-verification-v1", phase="verifying", run_id=binding["run_id"],
                binding_sha256=_digest(binding), run_success_authorized=False)


def _bound(request, order, frozen):
    root, base = _binding(request, order, seeded=True)
    if (not isinstance(frozen, list) or len(frozen) < 2 or frozen[-1].get("order") != order
            or frozen[-1]["run"].get("job_id") != root.name):
        raise ValueError("completion proof frozen authority differs")
    run = frozen[-1]["run"]
    bill = run.get(PUBLICATION_SETTLEMENT_FIELD)
    if (run.get("status") != "running" or COMPLETION_FIELD in run or VERIFICATION_FIELD in run
            or not isinstance(bill, dict) or bill.get("version") != "seeded-tpe-publication-settlement-v1"
            or bill.get("run_id") != root.name or bill.get("phase") != "published"
            or not _seconds(bill.get("charged_seconds")) or type(bill.get("reserved_epochs")) is not int
            or bill["reserved_epochs"] < 1
            or bill.get("settlement_performed") is not True or bill.get("run_success_authorized") is not False
            or run.get(PUBLICATION_FIELD, {}).get("phase") != "published"):
        raise ValueError("completion proof requires unconsumed committed publication")
    _limit_deadline(_Deadline(3600, None), run)
    return root, {**base, "version": "seeded-tpe-completion-proof-supervision-v1", "run_id": root.name,
                  "authority_sha256": _digest(frozen), "source_bill_sha256": _digest(bill)}


class _ProofOwner:
    verification_field = VERIFICATION_FIELD
    publication_settlement_field = PUBLICATION_SETTLEMENT_FIELD
    completion_directory = "seeded-tpe-completion"

    def __init__(self, repository, request, order, deadline):
        self.repository, self.request, self.order, self.deadline = repository, request, copy.deepcopy(order), deadline
        record = repository.get_run_with_order(request.runtime.run_id)
        if VERIFICATION_FIELD in record["run"]:
            raise OrderConflictError("completion verification opportunity already consumed")
        self.frozen = capture_seeded_retry_chain(repository, request.runtime.local_workspace().absolute().parent,
            record["run"]["source_job_id"], request.runtime.run_id, _contract=SEEDED_CONTRACT)
        self.root, self.binding = _bound(request, order, self.frozen)
        _limit_deadline(deadline, self.frozen[-1]["run"])
        self.paths = _paths(self.root)
        self.claim = _claim(self.binding)
        self.actual = [*self.frozen[:-1], {**self.frozen[-1], "run": {**self.frozen[-1]["run"], VERIFICATION_FIELD: self.claim}}]
        self.armed = self.recorded = False

    def arm(self):
        self.deadline.raise_if_requested("completion_proof_claim")
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.repository._assert_authority(connection, self.frozen)
            paths = [*self.paths.values(), self.root / self.completion_directory]
            if self.armed or any(os.path.lexists(io_path(path)) or plain_path(io_path(path).resolve()) != path for path in paths):
                raise ValueError("completion proof files already exist or are redirected")
            _publish(self.paths["source"], self.frozen)
            _publish(self.paths["start"], self.binding)
            self.repository._upsert_run(connection, self.actual[-1]["run"])
            self.deadline.raise_if_requested("completion_proof_claim_commit")
        self.armed = True

    def record(self, stopped):
        if not self.armed or self.recorded:
            raise ValueError("completion proof stop requires its armed owner")
        stopped = copy.deepcopy(stopped)
        _validate_stop(stopped)
        if (_decode(_read(self.paths["source"])) != self.frozen or _decode(_read(self.paths["start"])) != self.binding):
            raise ValueError("completion proof start changed")
        _publish(self.paths["exit"], dict(binding=self.binding, stopped=stopped,
            elapsed_seconds_upper_bound=self.deadline.elapsed(), run_success_authorized=False))
        self.recorded = True

    def settle(self, proof=None):
        if not self.recorded:
            raise ValueError("completion proof requires actual owned stop")
        raw = _read(self.paths["exit"])
        exit_receipt = _decode(raw)
        stopped = exit_receipt["stopped"]
        _validate_stop(stopped)
        upper = exit_receipt["elapsed_seconds_upper_bound"]
        bill = self.frozen[-1]["run"][self.publication_settlement_field]
        if (set(exit_receipt) != {"binding", "stopped", "elapsed_seconds_upper_bound", "run_success_authorized"}
                or exit_receipt["binding"] != self.binding or exit_receipt["run_success_authorized"] is not False
                or not _seconds(upper)
                or upper < stopped["elapsed_seconds"]):
            raise ValueError("completion proof stop or total time differs")
        proof_raw = _read(self.paths["proof"]) if os.path.lexists(io_path(self.paths["proof"])) else None
        phase = "proof_unconfirmed" if proof_raw is not None else "verification_stopped"
        if proof is not None:
            if (not isinstance(proof, dict) or proof_raw is None or _decode(proof_raw) != proof or set(proof) != {"binding", "evidence"}
                    or not isinstance(proof["evidence"], dict)
                    or proof["binding"] != self.binding or stopped["timed_out"] or stopped["tree"]["exitcode"] != 0
                    or upper >= bill["remaining_seconds"] or proof["evidence"].get("authority_sha256") != _digest(self.frozen)
                    or proof["evidence"].get("settlement_sha256") != _digest(bill)
                    or proof["evidence"].get("run_success_authorized") is not False):
                raise ValueError("completion proof result differs or exhausted budget")
            phase = "verified"
        report = {**self.claim, "phase": phase, "source_bill_sha256": _digest(bill),
            "stopped_receipt_sha256": _digest(exit_receipt), "proof_sha256": _digest(_decode(proof_raw)) if proof_raw else None,
            "elapsed_seconds_upper_bound": upper, "charged_seconds": bill["charged_seconds"] + upper,
            "remaining_seconds": max(0., bill["remaining_seconds"] - upper), "reserved_epochs": bill["reserved_epochs"],
            "settlement_performed": True}
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self.repository._assert_authority(connection, self.actual)
            if (_read(self.paths["exit"]) != raw or _decode(_read(self.paths["source"])) != self.frozen
                    or _decode(_read(self.paths["start"])) != self.binding
                    or (os.path.lexists(io_path(self.paths["proof"])) if proof_raw is None else _read(self.paths["proof"]) != proof_raw)):
                raise ValueError("completion proof evidence changed before settlement")
            self.repository._upsert_run(connection, {**self.actual[-1]["run"], self.verification_field: report})
        return report


def _completion_proof_worker(context):
    if not callable(context.remaining_budget):
        raise ValueError("completion proof worker requires owner deadline transport")
    token = _Deadline(context.remaining_budget(), context.cancellation_token)
    root = context.runtime.local_workspace().absolute()
    repository = ProductionOrderRepository(root.parent)
    paths = _paths(root)
    frozen = _decode(_read(paths["source"]))
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    _, binding = _bound(request, frozen[-1]["order"], frozen)
    actual = [*frozen[:-1], {**frozen[-1], "run": {**frozen[-1]["run"], VERIFICATION_FIELD: _claim(binding)}}]
    if _decode(_read(paths["start"])) != binding:
        raise ValueError("completion proof worker start differs")
    reader = _FrozenCompletionReader(repository, actual, frozen, token)
    evidence = inspect_seeded_completion(reader, root.parent, root.name, cancellation_token=token)
    token.raise_if_requested("completion_proof_receipt")
    proof = dict(binding=binding, evidence=evidence)
    _publish(paths["proof"], proof)
    return NodeExecutionResult(outputs=proof)


def execute_owned_seeded_completion_verification(repository, jobs_root, run_id, *, cancellation_token=None):
    deadline = _Deadline(3600, cancellation_token)
    record = repository.get_run_with_order(run_id)
    _limit_deadline(deadline, record["run"])
    root = Path(jobs_root).absolute() / run_id
    context = prepare_seeded_tpe_order(record["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = _ProofOwner(repository, request, record["order"], deadline)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _completion_proof_worker))
    try:
        result = NodeProcessExecutor(timeout_seconds=deadline.seconds, require_parent_death_containment=True).execute(
            registry, request, cancellation_token=cancellation_token,
            remaining_budget=lambda: max(0., deadline.seconds - deadline.elapsed()),
            before_process_start=owner.arm, on_process_stopped=owner.record)
    except Exception as error:
        if owner.recorded:
            try:
                error.seeded_completion_verification = owner.settle()
            except Exception as settlement_error:
                error.seeded_completion_verification_error = str(settlement_error)[:1000]
        raise
    return dict(evidence=result.outputs["evidence"], settlement=owner.settle(result.outputs), run_success_authorized=False)


def inspect_seeded_completion_verification(repository, jobs_root, run_id, *, cancellation_token=None):
    """Reprove saved accounting and current numerics; no writes or admission."""
    deadline = _Deadline(3600, cancellation_token)
    deadline.raise_if_requested("completion_verification_inspection")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before.get("run", {}) if isinstance(before, dict) else {}
    report = run.get(VERIFICATION_FIELD)
    if (run.get("status") != "running" or run.get("job_id") != run_id or COMPLETION_FIELD in run
            or not isinstance(report, dict) or report.get("phase") != "verified"
            or report.get("settlement_performed") is not True or report.get("run_success_authorized") is not False):
        raise ValueError("completion verification inspection requires committed verified report")
    _limit_deadline(deadline, run, bill_field=VERIFICATION_FIELD)
    root = Path(jobs_root).absolute() / run_id
    paths = _paths(root)
    raw = {name: _read(path) for name, path in paths.items()}
    frozen, start, proof, stopped_receipt = [_decode(raw[name]) for name in ("source", "start", "proof", "exit")]
    context = prepare_seeded_tpe_order(before["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    _, binding = _bound(request, before["order"], frozen)
    actual = capture_seeded_retry_chain(repository, root.parent, run["source_job_id"], run_id,
        cancellation_token=deadline, _contract=SEEDED_CONTRACT)
    expected_actual = [*frozen[:-1], {**frozen[-1], "run": {**frozen[-1]["run"], VERIFICATION_FIELD: report}}]
    if actual != expected_actual or actual[-1] != before or start != binding:
        raise ValueError("completion verification authority or start differs")
    if (not isinstance(stopped_receipt, dict)
            or set(stopped_receipt) != {"binding", "stopped", "elapsed_seconds_upper_bound", "run_success_authorized"}
            or stopped_receipt["binding"] != binding or stopped_receipt["run_success_authorized"] is not False):
        raise ValueError("completion verification stop binding differs")
    stop = stopped_receipt["stopped"]
    _validate_stop(stop)
    upper = stopped_receipt["elapsed_seconds_upper_bound"]
    bill = frozen[-1]["run"][PUBLICATION_SETTLEMENT_FIELD]
    if (not _seconds(upper) or upper < stop["elapsed_seconds"] or upper >= bill["remaining_seconds"]
            or stop["timed_out"] or stop["tree"]["exitcode"] != 0
            or not isinstance(proof, dict) or set(proof) != {"binding", "evidence"}
            or proof["binding"] != binding or not isinstance(proof["evidence"], dict)):
        raise ValueError("completion verification proof did not finish within owned budget")
    expected_report = {**_claim(binding), "phase": "verified", "source_bill_sha256": _digest(bill),
        "stopped_receipt_sha256": _digest(stopped_receipt), "proof_sha256": _digest(proof),
        "elapsed_seconds_upper_bound": upper, "charged_seconds": bill["charged_seconds"] + upper,
        "remaining_seconds": max(0., bill["remaining_seconds"] - upper), "reserved_epochs": bill["reserved_epochs"],
        "settlement_performed": True}
    if _digest(report) != _digest(expected_report):
        raise ValueError("completion verification accounting differs from actual stop")
    reader = _FrozenCompletionReader(repository, actual, frozen, deadline)
    evidence = inspect_seeded_completion(reader, root.parent, run_id, cancellation_token=deadline)
    if evidence != proof["evidence"]:
        raise ValueError("completion verification proof differs from current numerical evidence")
    if ({name: _read(path) for name, path in paths.items()} != raw
            or reader.get_run_with_order(run_id) != frozen[-1]
            or _bound(request, before["order"], frozen) != (root, binding)):
        raise ValueError("completion verification evidence changed during inspection")
    deadline.raise_if_requested("completion_verification_inspection_return")
    return dict(evidence=evidence, settlement=copy.deepcopy(report), run_success_authorized=False)
