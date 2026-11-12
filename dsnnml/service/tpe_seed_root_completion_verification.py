"""Owned root completion proof; shared transaction lifecycle, root authority."""

import copy
import re
from pathlib import Path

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
from dsnnml.service.tpe_seed_completion import _digest, _FrozenCompletionReader, _limit_deadline
from dsnnml.service.tpe_seed_completion_verification import _ProofOwner
from dsnnml.service.tpe_seed_root_completion import inspect_seeded_root_completion
from dsnnml.service.tpe_seed_root_publication import ROOT_PUBLICATION_FIELD
from dsnnml.service.tpe_seed_root_publication_settlement import ROOT_PUBLICATION_SETTLEMENT_FIELD
from dsnnml.service.tpe_supervision import _binding, _validate_stop

ROOT_VERIFICATION_FIELD = "tpe_seed_root_completion_verification"


def _paths(root):
    return {name: root / ("seeded-tpe-root-completion-" + name + ".json") for name in ("source", "start", "proof", "exit")}


def _claim(binding):
    return dict(version="seeded-tpe-root-completion-verification-v1", phase="verifying", run_id=binding["run_id"],
                binding_sha256=_digest(binding), run_success_authorized=False)


def _bound(request, order, frozen):
    root, base = _binding(request, order, seeded=True)
    if not isinstance(frozen, list) or len(frozen) != 1 or frozen[0].get("order") != order:
        raise ValueError("root completion proof frozen authority differs")
    run = frozen[0].get("run", {})
    bill = run.get(ROOT_PUBLICATION_SETTLEMENT_FIELD)
    if (run.get("job_id") != root.name or run.get("root_job_id") != root.name or run.get("source_job_id") != ""
            or type(run.get("attempt")) is not int or run["attempt"] != 1 or run.get("status") != "running"
            or run.get("internal_execution_contract") != SEEDED_CONTRACT or ROOT_VERIFICATION_FIELD in run
            or not isinstance(bill, dict) or bill.get("version") != "seeded-tpe-root-publication-settlement-v1"
            or bill.get("run_id") != root.name or bill.get("phase") != "published"
            or not _seconds(bill.get("charged_seconds")) or type(bill.get("reserved_epochs")) is not int
            or bill["reserved_epochs"] < 1 or bill.get("settlement_performed") is not True
            or bill.get("run_success_authorized") is not False or run.get(ROOT_PUBLICATION_FIELD, {}).get("phase") != "published"):
        raise ValueError("root completion proof requires unconsumed committed publication")
    _limit_deadline(_Deadline(3600, None), run, bill_field=ROOT_PUBLICATION_SETTLEMENT_FIELD)
    return root, {**base, "version": "seeded-tpe-root-completion-proof-supervision-v1", "run_id": root.name,
                  "authority_sha256": _digest(frozen), "source_bill_sha256": _digest(bill)}


class _RootProofOwner(_ProofOwner):
    verification_field = ROOT_VERIFICATION_FIELD
    publication_settlement_field = ROOT_PUBLICATION_SETTLEMENT_FIELD
    completion_directory = "seeded-tpe-root-completion"

    def __init__(self, repository, request, order, deadline):
        self.repository, self.request, self.order, self.deadline = repository, request, copy.deepcopy(order), deadline
        record = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
        if not isinstance(record, dict):
            raise ValueError("root completion Run missing")
        if ROOT_VERIFICATION_FIELD in record["run"]:
            raise OrderConflictError("root completion verification opportunity already consumed")
        self.frozen = [record]
        self.root, self.binding = _bound(request, order, self.frozen)
        _limit_deadline(deadline, record["run"], bill_field=ROOT_PUBLICATION_SETTLEMENT_FIELD)
        self.paths, self.claim = _paths(self.root), _claim(self.binding)
        self.actual = [{**record, "run": {**record["run"], ROOT_VERIFICATION_FIELD: self.claim}}]
        self.armed = self.recorded = False


def _root_completion_proof_worker(context):
    if not callable(context.remaining_budget):
        raise ValueError("root completion proof requires owner deadline")
    token = _Deadline(context.remaining_budget(), context.cancellation_token)
    root = context.runtime.local_workspace().absolute()
    repository = ProductionOrderRepository(root.parent)
    paths = _paths(root)
    frozen = _decode(_read(paths["source"]))
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    _, binding = _bound(request, frozen[0]["order"], frozen)
    actual = [{**frozen[0], "run": {**frozen[0]["run"], ROOT_VERIFICATION_FIELD: _claim(binding)}}]
    if _decode(_read(paths["start"])) != binding:
        raise ValueError("root completion proof startup differs")
    reader = _FrozenCompletionReader(repository, actual, frozen, token)
    evidence = inspect_seeded_root_completion(reader, root.parent, root.name, cancellation_token=token)
    token.raise_if_requested("root_completion_proof_receipt")
    proof = dict(binding=binding, evidence=evidence)
    _publish(paths["proof"], proof)
    return NodeExecutionResult(outputs=proof)


def execute_owned_root_completion_verification(repository, jobs_root, run_id, *, cancellation_token=None):
    deadline = _Deadline(3600, cancellation_token)
    deadline.raise_if_requested("root_completion_owner_start")
    record = repository.get_run_with_order(run_id)
    if not isinstance(record, dict):
        raise ValueError("root completion Run missing")
    _limit_deadline(deadline, record["run"], bill_field=ROOT_PUBLICATION_SETTLEMENT_FIELD)
    root = Path(jobs_root).absolute() / run_id
    context = prepare_seeded_tpe_order(record["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = _RootProofOwner(repository, request, record["order"], deadline)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _root_completion_proof_worker))
    try:
        result = NodeProcessExecutor(timeout_seconds=deadline.seconds, require_parent_death_containment=True).execute(
            registry, request, cancellation_token=deadline,
            remaining_budget=lambda: max(0., deadline.seconds - deadline.elapsed()),
            before_process_start=owner.arm, on_process_stopped=owner.record)
    except Exception as error:
        if owner.recorded:
            try:
                error.seeded_root_completion_verification = owner.settle()
            except Exception as settlement_error:
                error.seeded_root_completion_verification_error = str(settlement_error)[:1000]
        raise
    return dict(evidence=result.outputs["evidence"], settlement=owner.settle(result.outputs), run_success_authorized=False)


def inspect_root_completion_verification(repository, jobs_root, run_id, *, cancellation_token=None):
    """Independently reprove committed verification; no writes or admission."""
    deadline = _Deadline(3600, cancellation_token)
    deadline.raise_if_requested("root_verification_inspection_start")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError("root verification requires safe Run id")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before.get("run", {}) if isinstance(before, dict) else {}
    report = run.get(ROOT_VERIFICATION_FIELD)
    if (run.get("status") != "running" or run.get("job_id") != run_id
            or not isinstance(report, dict) or report.get("phase") != "verified"
            or report.get("settlement_performed") is not True or report.get("run_success_authorized") is not False):
        raise ValueError("root verification inspection requires committed verified report")
    _limit_deadline(deadline, run, bill_field=ROOT_VERIFICATION_FIELD)
    root = Path(jobs_root).absolute() / run_id
    paths = _paths(root)
    raw = {name: _read(path) for name, path in paths.items()}
    frozen, start, proof, receipt = [_decode(raw[name]) for name in ("source", "start", "proof", "exit")]
    context = prepare_seeded_tpe_order(before["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    _, binding = _bound(request, before["order"], frozen)
    actual = [{**frozen[0], "run": {**frozen[0]["run"], ROOT_VERIFICATION_FIELD: report}}]
    if _digest(actual) != _digest([before]) or start != binding:
        raise ValueError("root verification authority or startup differs")
    if (not isinstance(receipt, dict)
            or set(receipt) != {"binding", "stopped", "elapsed_seconds_upper_bound", "run_success_authorized"}
            or receipt["binding"] != binding or receipt["run_success_authorized"] is not False):
        raise ValueError("root verification stop binding differs")
    stop = receipt["stopped"]
    _validate_stop(stop)
    upper = receipt["elapsed_seconds_upper_bound"]
    bill = frozen[0]["run"][ROOT_PUBLICATION_SETTLEMENT_FIELD]
    if (not _seconds(upper) or upper < stop["elapsed_seconds"] or upper >= bill["remaining_seconds"]
            or stop["timed_out"] or stop["tree"]["exitcode"] != 0
            or not isinstance(proof, dict) or set(proof) != {"binding", "evidence"}
            or proof["binding"] != binding or not isinstance(proof["evidence"], dict)):
        raise ValueError("root verification proof lacks successful owned budget")
    expected = {**_claim(binding), "phase": "verified", "source_bill_sha256": _digest(bill),
        "stopped_receipt_sha256": _digest(receipt), "proof_sha256": _digest(proof),
        "elapsed_seconds_upper_bound": upper, "charged_seconds": bill["charged_seconds"] + upper,
        "remaining_seconds": max(0., bill["remaining_seconds"] - upper), "reserved_epochs": bill["reserved_epochs"],
        "settlement_performed": True}
    if _digest(report) != _digest(expected):
        raise ValueError("root verification accounting differs from actual stop")
    reader = _FrozenCompletionReader(repository, actual, frozen, deadline)
    evidence = inspect_seeded_root_completion(reader, jobs_root, run_id, cancellation_token=deadline)
    if _digest(evidence) != _digest(proof["evidence"]):
        raise ValueError("root verification proof differs from current numerical evidence")
    if ({name: _read(path) for name, path in paths.items()} != raw
            or reader.get_run_with_order(run_id) != frozen[0]
            or _bound(request, before["order"], frozen) != (root, binding)):
        raise ValueError("root verification evidence changed during inspection")
    deadline.raise_if_requested("root_verification_inspection_return")
    return dict(evidence=evidence, settlement=copy.deepcopy(report), run_success_authorized=False)
