"""Real failed probe/owned-tree receipt; no CNN training or retry dispatch."""

import json
import os

import pytest

from dsnnml.service import cnn_control_dispatch
from dsnnml.service.cnn_control_authority import reconstruct_control_request
from dsnnml.service.cnn_control_budget import FIELD
from dsnnml.service.cnn_control_order import plan_order_control
from dsnnml.service.cnn_control_recovery import inspect_failed_control_source
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_cnn_control_runner import _stage_fail, ready


@pytest.fixture
def stopped_root(tmp_path, monkeypatch):
    if os.name != "nt":
        pytest.skip("Recovery fixture requires an actual Windows owned-tree exit receipt")
    repo, ctx, config = ready(tmp_path, monkeypatch)
    monkeypatch.setattr(cnn_control_dispatch, "execute_qualified_cnn_control", _stage_fail)
    with pytest.raises(NodeExecutionError, match="controlled probe failure"):
        DefaultJobRunner(cnn_control_config=config)(ctx)
    run = repo.get_run("root")
    run["status"] = "failed"
    repo.upsert_run(run)
    (ctx.job_dir / "status.json").write_text(json.dumps(run), encoding="utf-8")
    return repo, ctx, config


def test_failed_root_observation_preserves_budget_and_cannot_dispatch(stopped_root):
    repo, ctx, config = stopped_root
    before = repo.get_run_with_order("root")
    observed = inspect_failed_control_source(repo, "root", config)
    value = observed["evidence"]
    assert value["training_ready"] is False and value["checkpoint_verified"] is False
    assert value["remaining_ms"] + value["charged_ms"] == 30000
    assert value["charged_ms"] > 0
    observed["recheck"]()
    value["remaining_ms"] = 999999  # returned report cannot mutate captured evidence
    observed["recheck"]()
    assert repo.get_run_with_order("root") == before
    plan = plan_order_control(before["order"], device="cpu").plan
    with pytest.raises(ValueError, match="running standalone"):
        reconstruct_control_request(repo, repo.jobs_dir, "root", plan)
    with pytest.raises(ValueError, match="failed standalone"):
        run = repo.get_run("root")
        run["status"] = "succeeded"
        repo.upsert_run(run)
        observed["recheck"]()


@pytest.mark.parametrize("fault", ["receipt_missing", "receipt_changed", "revoked", "disk_order", "request", "active_owner"])
def test_source_recheck_rejects_changed_evidence(stopped_root, fault, monkeypatch):
    repo, ctx, config = stopped_root
    observed = inspect_failed_control_source(repo, "root", config)
    if fault.startswith("receipt"):
        path = repo.jobs_dir / "control-budget-exits/root/cnn-control-root/exit.json"
        if fault == "receipt_missing":
            path.rename(path.with_suffix(".unavailable"))
        else:
            path.write_text("{}", encoding="utf-8")
    elif fault == "revoked":
        from pathlib import Path
        path = Path(config.qualifications_path)
        value = json.loads(path.read_text())
        value["policies"][0]["status"] = "revoked"
        path.write_text(json.dumps(value))
    elif fault == "disk_order":
        (ctx.job_dir / "order.json").write_text("{}")
    else:
        original = repo.get_run_with_order
        def changed(identifier):
            record = original(identifier)
            ledger = record["run"][FIELD]
            operation = ledger["operations"]["cnn-control-root"]
            if fault == "active_owner":
                operation["state"] = "started"
                operation.pop("receipt_sha256")
                operation.pop("charged_ms")
                ledger["active"] = "cnn-control-root"
                ledger["charged_ms"] = operation["reserved_ms"]
            else:
                operation["request_sha256"] = "f" * 64
            return record
        monkeypatch.setattr(repo, "get_run_with_order", changed)
    with pytest.raises((ValueError, OSError)):
        observed["recheck"]()
