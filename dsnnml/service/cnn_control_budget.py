"""Transactional control-training reservations in existing root Run JSON.

No training/launch, qualification or inferred liveness. Integer milliseconds
avoid balance drift. Only a bound durable supervisor receipt permits settlement;
without it a started operation remains precharged and fenced.
"""

import hashlib
import json
import re
from copy import deepcopy
from types import SimpleNamespace

from dsnnml.service.cnn_control_plan import read_control_plan
from dsnnml.service.cnn_execution import _parameters
from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository

FIELD = "cnn_control_budget"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _identity(repository, value):
    if type(value) is not str or not repository._valid_id(value):
        raise ValueError("invalid control budget identity")


def _root(connection, repository, root_id, attempt_id, parameters, *, replay=False):
    root = repository._run_with_order(connection, root_id)
    if (root is None or root["run"].get("root_job_id") != root_id
            or root["run"].get("source_job_id") or root["run"].get("attempt") != 1
            or root["run"].get("status") not in (
                {"pending", "running", "failed", "succeeded", "canceled"} if replay else {"pending", "running", "failed"})):
        raise OrderConflictError("control budget requires an active or failed root")
    nodes = root["order"].get("recipe_snapshot", {}).get("nodes", [])
    if len(nodes) != 1 or nodes[0].get("component") != "CNNFieldEncoder":
        raise OrderConflictError("control budget recipe differs from plan")
    resolved = _parameters(SimpleNamespace(parameters=nodes[0].get("parameters", {})))
    if parameters is not None and resolved != parameters:
        raise OrderConflictError("control budget recipe differs from plan")
    record = repository._run_with_order(connection, attempt_id)
    if record is None or record["run"].get("status") not in (
            {"pending", "running", "failed", "succeeded", "canceled"} if replay else {"pending", "running"}):
        raise OrderConflictError("control budget attempt is not pending or running")
    seen = set()
    while True:
        run = record["run"]
        if (run["job_id"] in seen or len(seen) >= 32 or run.get("root_job_id") != root_id
                or record["order"] != root["order"] or type(run.get("attempt")) is not int):
            raise OrderConflictError("control budget lineage differs")
        seen.add(run["job_id"])
        if run["job_id"] == root_id:
            break
        parent = repository._run_with_order(connection, run.get("source_job_id", ""))
        if (parent is None or parent["run"].get("status") != "failed"
                or run["attempt"] != parent["run"].get("attempt", -1) + 1):
            raise OrderConflictError("control budget retry source differs")
        record = parent
    return root


def _validate(ledger, binding):
    if (type(binding) is not dict or binding.keys() != {
            "root_run_id", "budget_id", "plan_sha256", "order_sha256", "total_ms"}
            or type(binding["root_run_id"]) is not str or not ProductionOrderRepository._valid_id(binding["root_run_id"])
            or type(binding["budget_id"]) is not str or not 0 < len(binding["budget_id"]) <= 128
            or not binding["budget_id"].strip() or binding["budget_id"] != binding["budget_id"].strip()
            or any(type(binding[key]) is not str or not re.fullmatch("[0-9a-f]{64}", binding[key])
                   for key in ("plan_sha256", "order_sha256"))
            or type(binding["total_ms"]) is not int or not 1000 <= binding["total_ms"] <= 3600000
            or binding["total_ms"] % 1000):
        raise ValueError("invalid control budget binding")
    if (type(ledger) is not dict or ledger.keys() != {"contract", "binding", "charged_ms", "active", "operations"}
            or ledger["contract"] != "cnn-control-budget-v1" or ledger["binding"] != binding
            or type(ledger["operations"]) is not dict or len(ledger["operations"]) > 32
            or type(ledger["charged_ms"]) is not int or ledger["charged_ms"] < 0):
        raise ValueError("invalid control budget ledger")
    total = 0
    active = []
    attempts = set()
    for identifier, operation in ledger["operations"].items():
        fields = {"operation_id", "attempt_run_id", "request_sha256", "reserved_ms", "state"}
        if type(operation) is dict and operation.get("state") == "settled":
            fields |= {"charged_ms", "receipt_sha256"}
        if (type(operation) is not dict or operation.keys() != fields
                or operation["operation_id"] != identifier
                or type(identifier) is not str or not ProductionOrderRepository._valid_id(identifier)
                or type(operation["attempt_run_id"]) is not str
                or not ProductionOrderRepository._valid_id(operation["attempt_run_id"])
                or type(operation["request_sha256"]) is not str
                or not re.fullmatch("[0-9a-f]{64}", operation["request_sha256"])
                or type(operation["reserved_ms"]) is not int or not 0 < operation["reserved_ms"] <= binding["total_ms"]
                or operation["state"] not in ("pending", "started", "closed_without_start", "settled")
                or operation["attempt_run_id"] in attempts):
            raise ValueError("invalid control budget operation")
        attempts.add(operation["attempt_run_id"])
        if operation["state"] == "settled":
            if (type(operation["charged_ms"]) is not int or operation["charged_ms"] < 0
                    or type(operation["receipt_sha256"]) is not str
                    or not re.fullmatch("[0-9a-f]{64}", operation["receipt_sha256"])):
                raise ValueError("invalid control budget settlement")
            total += operation["charged_ms"]
        else:
            total += operation["reserved_ms"]
        if operation["state"] in ("pending", "started"):
            active.append(identifier)
    if (len(active) > 1 or ledger["active"] != (active[0] if active else None)
            or ledger["charged_ms"] != total or active and total > binding["total_ms"]):
        raise ValueError("invalid control budget balance")


def reserve_control_budget(repository, root_id, attempt_id, plan, *, total_seconds,
                           operation_id, request_sha256, seconds):
    """Freeze plan/order/total and precharge once; replay never grants launch.

    Inputs come from trusted algorithm admission, not caller-approved metadata.
    Retry lineage and immutable root order are checked inside the transaction.
    """
    if (type(total_seconds) is not int or not 1 <= total_seconds <= 3600
            or type(seconds) is not int or not 1 <= seconds <= total_seconds):
        raise ValueError("invalid control budget reservation")
    return _reserve_control_budget(repository, root_id, attempt_id, plan, total_ms=total_seconds * 1000,
        operation_id=operation_id, request_sha256=request_sha256, milliseconds=seconds * 1000)


def reserve_remaining_control_budget(repository, root_id, attempt_id, plan, *, operation_id, request_sha256,
                                     authority_observations=()):
    """Precharge the existing root's exact remainder atomically for a new Run.

    No caller-supplied duration and no rounding to seconds. This is a budget
    primitive, not checkpoint/qualification/exit validation or a launch permit.
    Replay returns the original reservation even after its allowance is spent.
    """
    if attempt_id == root_id:
        raise ValueError("remaining control budget requires a distinct retry Run")
    return _reserve_control_budget(repository, root_id, attempt_id, plan, total_ms=None,
        operation_id=operation_id, request_sha256=request_sha256, milliseconds=None,
        authority_observations=authority_observations)


def _reserve_control_budget(repository, root_id, attempt_id, plan, *, total_ms,
                            operation_id, request_sha256, milliseconds, authority_observations=()):
    authority_observations = deepcopy(tuple(authority_observations))
    for identifier in (root_id, attempt_id, operation_id):
        _identity(repository, identifier)
    if type(request_sha256) is not str or re.fullmatch("[0-9a-f]{64}", request_sha256) is None:
        raise ValueError("invalid control budget reservation")
    value = read_control_plan(plan)
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        if authority_observations:
            repository._assert_authority(connection, authority_observations)
        observed = repository._run_with_order(connection, root_id)
        previous = observed["run"].get(FIELD) if observed is not None else None
        if total_ms is None:
            if type(previous) is not dict:
                raise OrderConflictError("remaining control budget requires existing root ledger")
            _validate(previous, previous.get("binding"))
            total_ms = previous["binding"]["total_ms"]
        replay = (type(previous) is dict and type(previous.get("operations")) is dict
                  and operation_id in previous["operations"])
        root = _root(connection, repository, root_id, attempt_id, value["parameters"], replay=replay)
        binding = {"root_run_id": root_id, "budget_id": value["budget_id"], "plan_sha256": plan.sha256,
                   "order_sha256": _digest(root["order"]), "total_ms": total_ms}
        ledger = root["run"].get(FIELD, {"contract": "cnn-control-budget-v1", "binding": binding,
                                    "charged_ms": 0, "active": None, "operations": {}})
        _validate(ledger, binding)
        existing = ledger["operations"].get(operation_id)
        if milliseconds is None:
            milliseconds = existing["reserved_ms"] if existing is not None else total_ms - ledger["charged_ms"]
        if milliseconds <= 0:
            raise TimeoutError("control cumulative budget exhausted")
        wanted = {"operation_id": operation_id, "attempt_run_id": attempt_id,
                  "request_sha256": request_sha256, "reserved_ms": milliseconds}
        if existing is not None:
            if any(existing[key] != item for key, item in wanted.items()):
                raise OrderConflictError("control budget idempotency differs")
            return {"root_run_id": root_id, **wanted, "state": existing["state"],
                    "replayed": True, "dispatch_authorized": False}
        if ledger["active"] is not None:
            raise OrderConflictError("control budget has an active owner")
        if any(item["attempt_run_id"] == attempt_id for item in ledger["operations"].values()):
            raise OrderConflictError("control budget attempt already reserved")
        if ledger["charged_ms"] + wanted["reserved_ms"] > binding["total_ms"]:
            raise TimeoutError("control cumulative budget exhausted")
        if attempt_id != root_id:
            from dsnnml.service.cnn_control_dispatch_gate import acquire_in_transaction

            acquire_in_transaction(repository, connection, attempt_id, root, operation_id)
        ledger["operations"][operation_id] = {**wanted, "state": "pending"}
        ledger["charged_ms"] += wanted["reserved_ms"]
        ledger["active"] = operation_id
        _validate(ledger, binding)
        root["run"][FIELD] = ledger
        repository._upsert_run(connection, root["run"])
    return {"root_run_id": root_id, **wanted, "state": "pending", "replayed": False, "dispatch_authorized": False}


def transition_control_budget(repository, reservation, *, start):
    """Atomically consume pending permission or close it without any refund.

    False means already consumed/closed. This state gate alone is NOT permission
    to train: qualification, process admission and budget clock remain required.
    """
    if type(start) is not bool or type(reservation) is not dict or reservation.keys() != {
            "root_run_id", "operation_id", "attempt_run_id", "request_sha256", "reserved_ms", "state",
            "replayed", "dispatch_authorized"}:
        raise ValueError("invalid control budget transition")
    if (type(reservation["replayed"]) is not bool or reservation["dispatch_authorized"] is not False
            or reservation["state"] not in ("pending", "started", "closed_without_start", "settled")):
        raise ValueError("invalid control budget transition flags")
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        record = repository._run_with_order(connection, reservation["root_run_id"])
        if record is None or FIELD not in record["run"]:
            raise OrderConflictError("control budget missing")
        ledger = record["run"][FIELD]
        if type(ledger) is not dict or "binding" not in ledger:
            raise ValueError("invalid control budget ledger")
        _validate(ledger, ledger["binding"])
        if (ledger["binding"]["root_run_id"] != reservation["root_run_id"]
                or ledger["binding"]["order_sha256"] != _digest(record["order"])):
            raise OrderConflictError("control budget root binding differs")
        operation = ledger["operations"].get(reservation["operation_id"])
        if operation is None or any(operation[key] != reservation[key] for key in (
                "operation_id", "attempt_run_id", "request_sha256", "reserved_ms")):
            raise OrderConflictError("control budget owner differs")
        if operation["state"] != "pending":
            return False
        if start:
            _root(connection, repository, reservation["root_run_id"], operation["attempt_run_id"], None)
        operation["state"] = "started" if start else "closed_without_start"
        if not start:
            ledger["active"] = None
        repository._upsert_run(connection, record["run"])
        return True


def settle_control_budget(repository, root_id, operation_id):
    """Settle only persisted supervisor evidence; replay preserves the balance.

    No elapsed value, outcome, client path or stopped flag is accepted here.
    Overshoot is charged rather than clamped. Job success is decided elsewhere.
    """
    from dsnnml.service.cnn_control_budget_exit import read_control_budget_exit

    _identity(repository, root_id)
    _identity(repository, operation_id)
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        record = repository._run_with_order(connection, root_id)
        if record is None or FIELD not in record["run"]:
            raise OrderConflictError("control budget missing")
        ledger = record["run"][FIELD]
        _validate(ledger, ledger["binding"])
        if ledger["binding"]["root_run_id"] != root_id or ledger["binding"]["order_sha256"] != _digest(record["order"]):
            raise OrderConflictError("control budget root binding differs")
        operation = ledger["operations"].get(operation_id)
        if operation is None or operation["state"] not in ("started", "settled"):
            raise OrderConflictError("control budget operation cannot settle")
        evidence = read_control_budget_exit(repository.jobs_dir, ledger["binding"], operation)
        if operation["state"] == "settled":
            if (operation["receipt_sha256"] != evidence["receipt_sha256"]
                    or operation["charged_ms"] != evidence["charged_ms"]):
                raise OrderConflictError("control budget settled evidence changed")
            return {"ledger": deepcopy(ledger), "replayed": True, "training_ready": False}
        if ledger["active"] != operation_id:
            raise OrderConflictError("control budget settlement owner differs")
        ledger["charged_ms"] += evidence["charged_ms"] - operation["reserved_ms"]
        operation.update(state="settled", charged_ms=evidence["charged_ms"], receipt_sha256=evidence["receipt_sha256"])
        ledger["active"] = None
        _validate(ledger, ledger["binding"])
        repository._upsert_run(connection, record["run"])
        return {"ledger": deepcopy(ledger), "replayed": False, "training_ready": False}
