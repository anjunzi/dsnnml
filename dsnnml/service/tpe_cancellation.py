"""Durable trusted-owner stop requests, separate from Run/accounting state."""

import copy
import hashlib
import os
from datetime import datetime
from datetime import timezone
from pathlib import Path

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_cnn_execution import _publish
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import CONTRACT, MULTI_CONTRACT, SEEDED_CONTRACT
from dsnnml.service.tpe_seed_authority import require_seeded_training_ancestors


def _binding(jobs_root, record):
    run = record.get("run", {}) if isinstance(record, dict) else {}
    contract = run.get("internal_execution_contract")
    if contract not in {CONTRACT, SEEDED_CONTRACT, MULTI_CONTRACT} or run.get("device") != "cpu":
        raise ValueError("TPE cancellation requires its registered CPU contract")
    if contract in {SEEDED_CONTRACT, MULTI_CONTRACT}:
        root_run = (run.get("attempt") == 1 and not run.get("source_job_id")
                    and run.get("root_job_id") == run.get("job_id"))
        direct_child = (type(run.get("attempt")) is int and run["attempt"] >= 2 and bool(run.get("source_job_id"))
                        and run.get("job_id") != run.get("root_job_id"))
        if type(run.get("attempt")) is not int or not (root_run or direct_child):
            raise ValueError("TPE cancellation requires a root or descendant")
    root = Path(jobs_root).absolute() / run["job_id"]
    if root.resolve(strict=True) != root or _decode(_read(root / "order.json")) != record["order"]:
        raise ValueError("TPE cancellation workspace or order differs")
    keys = ("job_id", "order_id", "root_job_id", "source_job_id", "attempt", "device",
            "internal_execution_contract", "delivery_options")
    return root, {"run": {k: run.get(k) for k in keys},
                  "order_sha256": hashlib.sha256(_bytes(record["order"])).hexdigest()}


def _bind_seeded_source(binding, authorities):
    """Pin failed ancestors; cancellation never approves their numerical budget."""
    run = authorities[-1]["run"]
    if run["internal_execution_contract"] == MULTI_CONTRACT and run["attempt"] >= 2:
        return {**binding, "ancestry_sha256": hashlib.sha256(_bytes(authorities[:-1])).hexdigest()}
    if run["internal_execution_contract"] == SEEDED_CONTRACT and run["attempt"] >= 2:
        require_seeded_training_ancestors(authorities, allow_preparation=True, allow_delivery=True)
        if run["attempt"] == 2:
            return {**binding, "source_sha256": hashlib.sha256(_bytes(authorities[0])).hexdigest()}
        return {**binding, "ancestry_sha256": hashlib.sha256(_bytes(authorities[:-1])).hexdigest()}
    return binding


def _load(path, binding):
    raw = _read(path)
    value = _decode(raw)
    if (not isinstance(value, dict) or set(value) != {"version", "binding", "requested_at", "reason"}
            or value["version"] != "tpe-cancellation-request-v1" or value["binding"] != binding
            or not isinstance(value["reason"], str) or len(value["reason"]) > 1024
            or not isinstance(value["requested_at"], str)
            or datetime.fromisoformat(value["requested_at"]).tzinfo is None or _read(path) != raw):
        raise ValueError("TPE cancellation request differs from its owner binding")
    return value


def observe_cancellation_binding(repository, jobs_root, record):
    """Shared read-only identity for owner tokens and runtime presentation."""
    root, binding = _binding(jobs_root, record)
    if (record["run"]["internal_execution_contract"] in {SEEDED_CONTRACT, MULTI_CONTRACT}
            and record["run"]["attempt"] >= 2):
        authorities = capture_delivery_authorities(repository, record,
                                                   _contract=record["run"]["internal_execution_contract"])
        binding = _bind_seeded_source(binding, authorities)
    return root, binding


def request_tpe_cancellation(repository, jobs_root, run_id, *, reason=""):
    """Persist first reason under the success-commit lock; never write canceling."""
    if not isinstance(reason, str) or len(reason) > 1024:
        raise ValueError("TPE cancellation reason must be a bounded string")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    if not isinstance(before, dict) or before["run"].get("status") != "running":
        raise ValueError("TPE cancellation requires an actual running Run")
    root, binding = _binding(jobs_root, before)
    authorities = capture_delivery_authorities(repository, before,
        _contract=before["run"]["internal_execution_contract"])
    binding = _bind_seeded_source(binding, authorities)
    path = root / "cancel-request.json"
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        checked_root, checked_binding = _binding(jobs_root, before)
        if (checked_root, _bind_seeded_source(checked_binding, authorities)) != (root, binding):
            raise ValueError("TPE cancellation binding changed")
        if os.path.lexists(path):
            return {"request": _load(path, binding), "reused": True}
        value = {"version": "tpe-cancellation-request-v1", "binding": binding,
                 "requested_at": datetime.now(timezone.utc).isoformat(), "reason": reason}
        _publish(path, value)
        return {"request": _load(path, binding), "reused": False}


class DurableTPECancellation:
    """Parent-side token observes durable intent at the existing safe points."""

    def __init__(self, repository, jobs_root, run_id, token=None):
        record = repository.get_run_with_order(run_id)
        root, self.binding = observe_cancellation_binding(repository, jobs_root, record)
        self.path = root / "cancel-request.json"
        self.token = token if token is not None else CancellationToken()

    def _observe(self):
        if os.path.lexists(self.path):
            self.token.request(_load(self.path, self.binding)["reason"])

    @property
    def is_requested(self):
        self._observe()
        return self.token.is_requested

    @property
    def reason(self):
        self._observe()
        return self.token.reason

    def raise_if_requested(self, safe_point=""):
        self._observe()
        self.token.raise_if_requested(safe_point)
