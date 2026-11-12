"""Actual owned settlement stop, including interrupted and lost commits."""

import os

import pytest

from dsnnml.service import tpe_seed_root_finalization_supervision as finalization
from dsnnml.service import tpe_seed_root_settlement_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionRequest
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_root_completion_verification import (
    execute_owned_root_completion_verification,
)
from dsnnml.service.tpe_seed_root_finalization_settlement import (
    ROOT_FINALIZATION_SETTLEMENT_FIELD,
    inspect_pending_root_finalization_settlement,
    load_settled_root_finalization,
)
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_root_completion import published_root
from tests.service.test_tpe_seed_root_completion_verification import _crash


def _controlled(context, mode):
    import torch

    from dsnnml.service import tpe_seed_root_finalization_settlement as settlement
    from dsnnml.service.order_repository import ProductionOrderRepository

    def forbidden(*args, **kwargs):
        raise AssertionError("settlement trained or exported")
    torch.optim.Adam.step = torch.onnx.export = forbidden
    root = context.runtime.local_workspace()
    repository = ProductionOrderRepository(root.parent)
    before = repository.get_run_with_order(root.name)
    with pytest.raises(ValueError, match="conflicts with owned"):
        settlement.settle_root_finalization(repository, root.parent, root.name)
    assert repository.get_run_with_order(root.name) == before
    if mode == "claimed":
        settlement.inspect_root_finalization = lambda *args, **kwargs: os._exit(85)
    result = supervision._root_settlement_worker(context)
    if mode == "committed":
        os._exit(85)
    return result


def _normal(context):
    return _controlled(context, "normal")


def _claimed(context):
    return _controlled(context, "claimed")


def _committed(context):
    return _controlled(context, "committed")


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned settlement")
@pytest.mark.parametrize("mode", ["normal", "claimed", "committed"])
def test_owned_root_settlement_observes_stop_without_reclaim(tmp_path, monkeypatch, mode):
    repository = published_root(tmp_path, monkeypatch, timeout_seconds=300)
    execute_owned_root_completion_verification(repository, tmp_path, "run")
    _forbid_writes(monkeypatch)
    monkeypatch.setattr(finalization, "_root_finalization_worker", _crash)
    with pytest.raises(NodeExecutionError):
        finalization.execute_owned_root_finalization(repository, tmp_path, "run")
    before = repository.get_run_with_order("run")
    root = tmp_path / "run"
    files = _files(root)
    monkeypatch.setattr(supervision, "_root_settlement_worker", {"normal": _normal, "claimed": _claimed,
                                                               "committed": _committed}[mode])
    if mode == "normal":
        result = supervision.execute_owned_root_finalization_settlement(repository, tmp_path, "run")
        stopped = result["stopped"]
        assert result["run"]["status"] == "failed"
        assert result["settlement"]["before_run"] == before["run"]
    else:
        with pytest.raises(NodeExecutionError) as caught:
            supervision.execute_owned_root_finalization_settlement(repository, tmp_path, "run")
        stopped = caught.value.seeded_root_settlement_stopped
        assert stopped["exitcode"] == 85
    assert stopped["tree_exit_status"] == "observed_empty_owned_job"
    assert stopped["elapsed_seconds_upper_bound"] >= stopped["process_elapsed_seconds_upper_bound"] >= 0
    assert not stopped["recovery_authorized"] and not stopped["run_success_authorized"]
    current, after = repository.get_run("run"), _files(root)
    assert all(after[name] == value for name, value in files.items())
    assert len(after) == len(files) + 3
    assert current[ROOT_FINALIZATION_SETTLEMENT_FIELD]["phase"] == ("settling" if mode == "claimed" else "settled")
    binding = supervision._owner_fields(root, before, True)
    assert current[ROOT_FINALIZATION_SETTLEMENT_FIELD]["supervision_sha256"] == binding["supervision_sha256"]
    if mode == "claimed":
        pending = inspect_pending_root_finalization_settlement(repository, tmp_path, "run")
        assert current["status"] == "running" and pending["owner_liveness"] == "unproven"
        joined = supervision.inspect_stopped_pending_root_settlement(repository, tmp_path, "run")
        assert joined["pending"] == pending and joined["stopped"] == stopped
        assert joined["owner_liveness"] == "observed_empty_owned_job"
        assert joined["settlement_elapsed_seconds_upper_bound"] == stopped["elapsed_seconds_upper_bound"]
        assert not joined["recovery_authorized"] and not joined["settlement_performed"]
    else:
        assert load_settled_root_finalization(repository, tmp_path, "run")["run"] == current
    with pytest.raises(ValueError, match="unconsumed"):
        supervision.execute_owned_root_finalization_settlement(repository, tmp_path, "run")
    assert repository.get_run("run") == current and _files(root) == after
    context = prepare_seeded_tpe_order(before["order"], root, "run")["context"]
    request = NodeExecutionRequest(f"run:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    assert supervision.inspect_root_settlement_stopped(request, before) == stopped
    # A lost receipt cannot be reconstructed from the closed Run or old logs.
    exit_path = supervision._paths(root)[2]
    exit_path.rename(exit_path.with_suffix(".held"))
    with pytest.raises((ValueError, FileNotFoundError)):
        supervision.inspect_root_settlement_stopped(request, before)
    assert repository.get_run("run") == current
    if mode == "claimed":
        with pytest.raises((ValueError, FileNotFoundError)):
            supervision.inspect_stopped_pending_root_settlement(repository, tmp_path, "run")
        assert repository.get_run("run") == current
    altered = {**current, ROOT_FINALIZATION_SETTLEMENT_FIELD: {
        **current[ROOT_FINALIZATION_SETTLEMENT_FIELD], "supervision_sha256": "0" * 64}}
    with repository._connect() as connection:
        repository._upsert_run(connection, altered)
    inspect = inspect_pending_root_finalization_settlement if mode == "claimed" else load_settled_root_finalization
    with pytest.raises(ValueError, match="supervision digest"):
        inspect(repository, tmp_path, "run")
    assert repository.get_run("run") == altered
