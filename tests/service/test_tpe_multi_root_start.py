"""Vector root authority must remain locked through one-shot start publication."""

import sqlite3

import pytest

from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order
from dsnnml.service.tpe_queue import transition_queued_multi_root
from dsnnml.service.tpe_supervision import MultiTPERegisteredRootStopRecorder
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_queue import pending


def owner(repository, root):
    order = repository.get_run_with_order(root.name)["order"]
    context = prepare_multi_tpe_order(order, root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    return MultiTPERegisteredRootStopRecorder(repository, request, order)


@pytest.mark.parametrize("fault", ["failed", "canceled", "metadata", "status_file", "order_file", "intent", "attempt"])
def test_stale_vector_root_cannot_publish_start(tmp_path, fault):
    repository, root = pending(tmp_path)
    transition_queued_multi_root(repository, tmp_path, root.name, start=True)
    recorder = owner(repository, root)
    if fault in {"failed", "canceled", "metadata"}:
        run = repository.get_run(root.name)
        key, value = ("status", fault) if fault != "metadata" else ("owner_changed", True)
        with repository._connect() as connection:
            repository._upsert_run(connection, {**run, key: value})
    elif fault == "attempt":
        (root / "tpe").mkdir()
    else:
        name = {"status_file": "status.json", "order_file": "order.json", "intent": "tpe-supervision-start.json"}[fault]
        (root / name).write_text("{}")
    before, files = repository.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        recorder.arm()
    assert not recorder.armed and not recorder.recorded
    assert repository.get_run(root.name) == before and _files(root) == files


def test_vector_start_holds_lock_and_cannot_replay(tmp_path, monkeypatch):
    repository, root = pending(tmp_path)
    transition_queued_multi_root(repository, tmp_path, root.name, start=True)
    first, second = owner(repository, root), owner(repository, root)
    arm = first._arm_registered

    def locked():
        with sqlite3.connect(repository.db_path, timeout=0) as connection:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                connection.execute("BEGIN IMMEDIATE")
        return arm()

    monkeypatch.setattr(first, "_arm_registered", locked)
    before = repository.get_run(root.name)
    first.arm()
    files = _files(root)
    with pytest.raises(ValueError):
        second.arm()
    assert first.armed and not second.armed
    assert _files(root) == files and repository.get_run(root.name) == before
