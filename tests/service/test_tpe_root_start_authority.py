"""Root start checks and intent publication share the lifecycle write lock."""

import sqlite3

import pytest

from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.tpe_order_contract import prepare_tpe_order
from dsnnml.service.tpe_supervision import TPERegisteredRootStopRecorder
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_root_dispatch import _setup


def _owner(repo, root):
    order = repo.get_run_with_order(root.name)["order"]
    context = prepare_tpe_order(order, root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    return TPERegisteredRootStopRecorder(repo, request, order)


@pytest.mark.parametrize("fault", ["failed", "canceled", "metadata", "status_file", "order_file", "intent", "attempt"])
def test_stale_root_owner_cannot_arm_or_write(tmp_path, fault):
    repo, root = _setup(tmp_path)
    owner = _owner(repo, root)
    if fault in {"failed", "canceled", "metadata"}:
        run = repo.get_run(root.name)
        key, value = ("status", fault) if fault != "metadata" else ("owner_changed", True)
        with repo._connect() as connection:
            repo._upsert_run(connection, {**run, key: value})
    elif fault == "attempt":
        (root / "tpe").mkdir()
    else:
        name = {"status_file": "status.json", "order_file": "order.json", "intent": "tpe-supervision-start.json"}[fault]
        (root / name).write_text("{}")
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        owner.arm()
    assert not owner.armed and not owner.recorded
    assert repo.get_run(root.name) == before and _files(root) == files


def test_root_arm_holds_write_lock_and_second_owner_cannot_reuse(tmp_path, monkeypatch):
    repo, root = _setup(tmp_path)
    first, second = _owner(repo, root), _owner(repo, root)
    arm = first._arm_registered

    def locked():
        with sqlite3.connect(repo.db_path, timeout=0) as connection:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                connection.execute("BEGIN IMMEDIATE")
        return arm()

    monkeypatch.setattr(first, "_arm_registered", locked)
    before = repo.get_run(root.name)
    first.arm()
    assert first.armed and not first.recorded
    files = _files(root)
    with pytest.raises(ValueError):
        second.arm()
    assert not second.armed and _files(root) == files and repo.get_run(root.name) == before
