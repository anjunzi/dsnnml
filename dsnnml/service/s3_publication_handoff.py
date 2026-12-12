"""Preparation-to-publisher gate, committed with its owning Run transitions.

Absence of a publisher journal is never proof of no dispatch. A consumed gate
must retain the exact execution binding; old records are not backfilled.
"""

import os
import re
import threading
from copy import deepcopy

from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.pod_process_identity import capture_pod_process
from dsnnml.service.s3_publication_repository import _json

FIELD = "s3_publication_handoff"
CONTRACT = "s3-publication-handoff-v1"
REQUIRED_CONTRACT = "s3-service-prepared-publication-v1"


def initial(preparation):
    return dict(contract=CONTRACT, preparation_binding=preparation["binding"],
                intent_checksum=preparation["intent_checksum"], phase="preparing", execution_binding=None)


def validated(repository, record):
    from dsnnml.service.s3_publication_preparation import FIELD as PREPARATION_FIELD
    from dsnnml.service.s3_publication_preparation import _validated

    run = record["run"]
    if PREPARATION_FIELD not in run:
        required = run.get("s3_publication_required")
        if FIELD in run or isinstance(required, dict) and required.get("contract") == REQUIRED_CONTRACT:
            raise OrderConflictError("publication handoff lacks its original preparation")
        return None
    preparation = _validated(repository, record)
    gate = run.get(FIELD)
    if (type(gate) is not dict or set(gate) != {
            "contract", "preparation_binding", "intent_checksum", "phase", "execution_binding"}
            or gate["contract"] != CONTRACT or gate["preparation_binding"] != preparation["binding"]
            or gate["intent_checksum"] != preparation["intent_checksum"]
            or type(gate["phase"]) is not str
            or gate["phase"] not in {"preparing", "ready", "started"}):
        raise OrderConflictError("publication handoff missing or changed; no historical backfill")
    state, execution = run.get("s3_publication"), run.get("s3_publication_execution")
    if gate["phase"] == "preparing":
        if state is not None or execution is not None or gate["execution_binding"] is not None:
            raise OrderConflictError("unregistered publication handoff has later-stage evidence")
    else:
        if (type(state) is not dict or state.get("intent_checksum") != gate["intent_checksum"]
                or state.get("intent_json") != preparation["intent_json"]
                or state.get("result_checksum") != preparation["result_checksum"]):
            raise OrderConflictError("publication handoff differs from fixed intent or results")
        if gate["phase"] == "ready":
            if execution is not None or gate["execution_binding"] is not None or state.get("receipts"):
                raise OrderConflictError("unconsumed publication handoff has execution or receipt evidence")
        elif (type(gate["execution_binding"]) is not str
                or re.fullmatch(r"[0-9a-f]{64}", gate["execution_binding"]) is None
                or type(execution) is not dict or execution.get("binding") != gate["execution_binding"]):
            raise OrderConflictError("consumed publication handoff lost or replaced its execution")
    return gate


def register_intent(repository, record, state):
    gate = validated(repository, record)
    if gate is None:
        return record["run"]
    preparation = record["run"]["s3_publication_preparation"]
    if (state["intent_checksum"] != preparation["intent_checksum"]
            or state["intent_json"] != preparation["intent_json"]
            or state.get("result_checksum") != preparation["result_checksum"]):
        raise OrderConflictError("publication cannot replace its preparation draft")
    if gate["phase"] != "preparing":
        raise OrderConflictError("publication handoff was already registered or consumed")
    if (preparation["state"] != "active" or preparation["owner"] != capture_pod_process(os.getpid())
            or preparation["thread_id"] != threading.get_ident()):
        raise OrderConflictError("intent registration belongs to the active preparer")
    return {**record["run"], FIELD: {**gate, "phase": "ready"}}


def consume(repository, record, execution):
    gate = validated(repository, record)
    if gate is None:
        return record["run"]
    preparation = record["run"]["s3_publication_preparation"]
    if (gate["phase"] != "ready" or preparation["state"] != "returned"
            or preparation["outcome"] != "normal"):
        raise OrderConflictError("publication requires an unused handoff and normal preparation return")
    repository.confirm_publication_preparation_stopped(record["run"]["job_id"])
    return {**record["run"], FIELD: {**gate, "phase": "started", "execution_binding": execution["binding"]}}


def protect_status_write(current, info):
    if FIELD not in current:
        if FIELD in info:
            raise OrderConflictError("publication handoff must be registered by its owner")
        return info
    if FIELD in info and _json(info[FIELD]) != _json(current[FIELD]):
        old, new = deepcopy(info[FIELD]), deepcopy(current[FIELD])
        if type(old) is not dict or type(new) is not dict:
            raise OrderConflictError("publication handoff cannot be replaced")
        old_phase, new_phase = old.pop("phase", None), new.pop("phase", None)
        old_execution, new_execution = old.pop("execution_binding", None), new.pop("execution_binding", None)
        rank = {"preparing": 0, "ready": 1, "started": 2}
        if (type(old_phase) is not str or type(new_phase) is not str
                or old_phase not in rank or new_phase not in rank or rank[old_phase] >= rank[new_phase]
                or old_execution is not None or new_phase != "started" and new_execution is not None
                or _json(old) != _json(new)):
            raise OrderConflictError("publication handoff cannot be advanced/reset by status writer")
    return {**info, FIELD: deepcopy(current[FIELD])}
