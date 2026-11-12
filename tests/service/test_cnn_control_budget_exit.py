"""Temporary ledger/receipts plus tiny supervised children; no CNN training."""

import errno
import hashlib
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from dsnnml.service.anomaly_preview_process import run_owned_preview
from dsnnml.service.cnn_control_budget import (
    FIELD,
    settle_control_budget,
    transition_control_budget,
)
from dsnnml.service.cnn_control_budget_exit import persist_control_budget_exit
from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from tests.service.test_cnn_control_budget import child, reserve, setup
from tests.service.test_cnn_control_preview_owner import stopped

REQUEST = b"actual-test-request"


def started(tmp_path):
    repo, plan = setup(tmp_path)
    reservation = reserve(repo, plan, digest=hashlib.sha256(REQUEST).hexdigest())
    assert transition_control_budget(repo, reservation, start=True)
    return repo, plan, reservation


def save(repo, *, elapsed=.1001):
    proof = stopped()
    proof["elapsed_seconds"] = elapsed
    return persist_control_budget_exit(repo, "root", "op.1", REQUEST, proof)


def test_settlement_reopen_idempotency_and_retry_preserve_charge(tmp_path):
    repo, plan, _ = started(tmp_path)
    save(repo)
    result = settle_control_budget(repo, "root", "op.1")
    assert result["ledger"]["charged_ms"] == 101  # conservative ceil, no float balance
    assert result["ledger"]["active"] is None and result["training_ready"] is False
    reopened = ProductionOrderRepository(tmp_path)
    assert settle_control_budget(reopened, "root", "op.1")["replayed"] is True
    repeated = reserve(reopened, plan, digest=hashlib.sha256(REQUEST).hexdigest())
    assert repeated["state"] == "settled" and repeated["replayed"] is True
    assert not transition_control_budget(reopened, repeated, start=True)
    child(reopened)
    reserve(reopened, plan, attempt="retry", operation="op.2", seconds=10)
    assert reopened.get_run("root")[FIELD]["charged_ms"] == 10101
    before = reopened.get_run("root")
    assert settle_control_budget(reopened, "root", "op.1")["replayed"] is True
    assert reopened.get_run("root") == before  # old replay never clears the new owner


def test_measured_overshoot_is_charged_not_hidden(tmp_path):
    repo, plan, _ = started(tmp_path)
    save(repo, elapsed=31.1231)
    result = settle_control_budget(repo, "root", "op.1")
    assert result["ledger"]["charged_ms"] == 31124
    child(repo)
    with pytest.raises(TimeoutError):
        reserve(repo, plan, attempt="retry", operation="op.2", seconds=1)


@pytest.mark.parametrize("fault", ["missing", "partial", "request", "plan", "active_child", "nan", "permission", "duplicate"])
def test_bad_receipt_never_releases_started_budget(tmp_path, fault):
    repo, _, _ = started(tmp_path)
    before = repo.get_run("root")
    if fault != "missing":
        path = save(repo)
        value = json.loads(path.read_bytes())
        if fault == "partial":
            path.write_bytes(b"{")
        elif fault == "duplicate":
            path.write_bytes(b'{"contract":"cnn-control-budget-exit-v1",' + path.read_bytes()[1:])
        else:
            if fault == "request":
                value["operation"]["request_sha256"] = "b" * 64
            elif fault == "plan":
                value["binding"]["plan_sha256"] = "b" * 64
            elif fault == "active_child":
                value["stopped"]["tree"]["active_processes"] = 1
            elif fault == "nan":
                value["stopped"]["elapsed_seconds"] = float("nan")
            else:
                value["training_ready"] = True
            path.write_text(json.dumps(value))
    with pytest.raises((ValueError, OSError)):
        settle_control_budget(repo, "root", "op.1")
    assert repo.get_run("root") == before


def test_changed_receipt_after_settlement_cannot_reprice(tmp_path):
    repo, _, _ = started(tmp_path)
    path = save(repo)
    settle_control_budget(repo, "root", "op.1")
    before = repo.get_run("root")
    value = json.loads(path.read_bytes())
    value["stopped"]["elapsed_seconds"] = 0
    path.write_text(json.dumps(value))
    with pytest.raises(OrderConflictError, match="evidence changed"):
        settle_control_budget(repo, "root", "op.1")
    assert repo.get_run("root") == before


def test_concurrent_settlement_only_charges_once(tmp_path):
    repo, _, _ = started(tmp_path)
    save(repo, elapsed=1.5)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: settle_control_budget(repo, "root", "op.1"), range(2)))
    assert sorted(item["replayed"] for item in results) == [False, True]
    assert repo.get_run("root")[FIELD]["charged_ms"] == 1500


def test_receipt_is_exclusive_and_requires_actual_request_digest(tmp_path):
    repo, _, _ = started(tmp_path)
    with pytest.raises(OrderConflictError, match="request differs"):
        persist_control_budget_exit(repo, "root", "op.1", b"other", stopped())
    path = save(repo)
    before = path.read_bytes()
    with pytest.raises(OSError) as rejected:
        save(repo)
    assert isinstance(rejected.value, FileExistsError) or rejected.value.errno == errno.ENOTEMPTY
    assert path.read_bytes() == before
    assert not list(path.parent.parent.glob(".pending-exit-*"))


def test_failed_receipt_fsync_never_publishes_settleable_file(tmp_path, monkeypatch):
    from dsnnml.service import cnn_control_budget_exit as exits

    repo, _, _ = started(tmp_path)
    before = repo.get_run("root")
    def fail(*args):
        raise OSError("injected fsync failure")
    with monkeypatch.context() as patch:
        patch.setattr(exits.os, "fsync", fail)
        with pytest.raises(OSError, match="fsync failure"):
            save(repo)
    with pytest.raises(FileNotFoundError):
        settle_control_budget(repo, "root", "op.1")
    assert repo.get_run("root") == before


@pytest.mark.parametrize("close", [False, True])
def test_unstarted_reservation_cannot_settle(tmp_path, close):
    repo, plan = setup(tmp_path)
    reservation = reserve(repo, plan)
    if close:
        transition_control_budget(repo, reservation, start=False)
    before = repo.get_run("root")
    with pytest.raises(OrderConflictError, match="cannot settle"):
        settle_control_budget(repo, "root", "op.1")
    assert repo.get_run("root") == before


@pytest.mark.skipif(os.name != "nt", reason="actual Windows owned supervisor")
@pytest.mark.parametrize("kind", ["success", "failed", "timeout"])
def test_actual_supervised_exit_charged_for_every_outcome(tmp_path, kind):
    repo, _, _ = started(tmp_path)
    action = {"success": "pass", "failed": "sys.exit(7)", "timeout": "import time; time.sleep(20)"}[kind]
    proof = run_owned_preview([sys.executable, "-c", "import sys; sys.stdin.buffer.read(); " + action],
                              request=REQUEST, timeout=.3 if kind == "timeout" else 5)
    persist_control_budget_exit(repo, "root", "op.1", REQUEST, proof)
    result = settle_control_budget(repo, "root", "op.1")
    assert result["ledger"]["charged_ms"] == math.ceil(proof["elapsed_seconds"] * 1000)
    assert result["ledger"]["active"] is None
    assert repo.get_run("root")["status"] == "pending"  # no invented training success
