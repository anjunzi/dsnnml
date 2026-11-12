"""Whole same-order TPE lineage snapshots, not numerical or execution approval."""

import copy
import re

from dsnnml.service.order_repository import AuthorityChangedError
from dsnnml.service.tpe_order_contract import CONTRACT


def capture_delivery_authorities(repository, before, *, cancellation_token=None, _contract=CONTRACT):
    """Pin every ancestor, oldest first, for existing repository CAS transactions."""
    records, seen = [], set()
    current = copy.deepcopy(before)
    order = before.get("order") if isinstance(before, dict) else None
    while True:
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_delivery_lineage")
        run = current.get("run") if isinstance(current, dict) else None
        if not isinstance(run, dict) or not isinstance(order, dict) or current.get("order") != order:
            raise ValueError("TPE delivery lineage authority is missing or crosses orders")
        run_id, root_id, attempt = run.get("job_id"), run.get("root_job_id"), run.get("attempt")
        if (any(not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value)
                for value in (run_id, root_id)) or run_id in seen
                or type(attempt) is not int or attempt < 1 or run.get("order_id") != order.get("order_id")
                or run.get("internal_execution_contract") != _contract or run.get("device") != "cpu"
                or run.get("delivery_options") != order.get("delivery_options", {})):
            raise ValueError("TPE delivery lineage identity invalid")
        if records:
            child = records[-1]["run"]
            if (run_id != child.get("source_job_id") or attempt != child["attempt"] - 1
                    or root_id != child["root_job_id"] or run.get("status") != "failed"):
                raise ValueError("TPE delivery lineage is not a direct failed ancestry")
        records.append(current)
        seen.add(run_id)
        parent = run.get("source_job_id")
        if attempt == 1:
            if parent or root_id != run_id:
                raise ValueError("TPE delivery root identity invalid")
            break
        if not isinstance(parent, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", parent) or parent in seen:
            raise ValueError("TPE delivery parent identity invalid or cyclic")
        current = copy.deepcopy(repository.get_run_with_order(parent))
    result = tuple(reversed(records))
    check_delivery_authorities(repository, result, cancellation_token=cancellation_token)
    return result


def check_delivery_authorities(repository, records, *, cancellation_token=None):
    for record in records:
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_delivery_lineage_recheck")
        if repository.get_run_with_order(record["run"]["job_id"]) != record:
            raise AuthorityChangedError("TPE delivery authority changed")
