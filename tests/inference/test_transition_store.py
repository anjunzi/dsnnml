"""Real temporary SQLite transactions, not a persistent session claim."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from dsnnml.inference import transition_store as module
from dsnnml.inference.transition_store import (
    TransitionCheckpointStore,
    TransitionStoreConflict,
    TransitionStoreError,
)

IDENTITY = "a" * 32


def test_reopen_cas_and_closed_tombstone(tmp_path):
    store = TransitionCheckpointStore(tmp_path)
    payload = {"step": 0, "state": [1., 2.]}
    assert store.save(IDENTITY, payload) == 0
    payload["state"][0] = 999
    reopened = TransitionCheckpointStore(tmp_path)
    assert reopened.active_ids() == [IDENTITY]
    read = reopened.read(IDENTITY)
    assert read["payload"]["state"] == [1., 2.]
    read["payload"]["state"][0] = 777
    assert store.read(IDENTITY)["payload"]["state"] == [1., 2.]
    assert reopened.save(IDENTITY, {"step": 1}, expected_revision=0) == 1
    for expected in (None, 0):
        with pytest.raises(TransitionStoreConflict):
            store.save(IDENTITY, {"step": 99}, expected_revision=expected)
    with pytest.raises(TransitionStoreConflict):
        store.close(IDENTITY, expected_revision=0)
    assert store.close(IDENTITY, expected_revision=1) == 2
    assert reopened.read(IDENTITY) == {"revision": 2, "status": "closed", "payload": None}
    assert reopened.active_ids() == []
    with pytest.raises(TransitionStoreConflict):
        reopened.save(IDENTITY, {"step": 99}, expected_revision=2)


def test_two_writers_only_one_revision_commits(tmp_path):
    store = TransitionCheckpointStore(tmp_path)
    store.save(IDENTITY, {"step": 0})
    stores = [TransitionCheckpointStore(tmp_path), TransitionCheckpointStore(tmp_path)]
    barrier = Barrier(2)

    def write(index):
        barrier.wait(timeout=5)
        try:
            return stores[index].save(IDENTITY, {"winner": index}, expected_revision=0)
        except TransitionStoreConflict:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(write, range(2)))
    assert results.count(1) == results.count("conflict") == 1
    assert store.read(IDENTITY)["revision"] == 1


@pytest.mark.parametrize("payload", [{"bad": float("nan")}, {"bad": object()}, {1: "bad"}, {"bad": 2**64}])
def test_invalid_json_preserves_previous_record(tmp_path, payload):
    store = TransitionCheckpointStore(tmp_path)
    store.save(IDENTITY, {"step": 0})
    with pytest.raises(TransitionStoreError):
        store.save(IDENTITY, payload, expected_revision=0)
    assert store.read(IDENTITY)["payload"] == {"step": 0}


def test_bounded_store_and_corruption_rejection(tmp_path, monkeypatch):
    store = TransitionCheckpointStore(tmp_path)
    monkeypatch.setattr(module, "MAX_RECORD_BYTES", 32)
    monkeypatch.setattr(module, "MAX_TOTAL_BYTES", 40)
    monkeypatch.setattr(module, "MAX_RECORDS", 2)
    store.save(IDENTITY, {"a": "123456789012345"})
    for identity, payload in ((IDENTITY, {"a": "x" * 100}), ("b" * 32, {"a": "123456789012345"})):
        with pytest.raises(TransitionStoreError):
            store.save(identity, payload, expected_revision=0 if identity == IDENTITY else None)
    assert store.read(IDENTITY)["revision"] == 0
    with sqlite3.connect(str(store.path)) as connection:
        connection.execute("UPDATE transitions SET payload=? WHERE id=?", (b'{"a":0}', IDENTITY))
    with pytest.raises(TransitionStoreError, match="摘要"):
        store.read(IDENTITY)


def test_unknown_schema_is_not_migrated(tmp_path):
    path = tmp_path / "transitions.sqlite3"
    with sqlite3.connect(str(path)) as connection:
        connection.execute("PRAGMA user_version=99")
    before = path.read_bytes()
    with pytest.raises(TransitionStoreError, match="不自动迁移"):
        TransitionCheckpointStore(tmp_path)
    assert path.read_bytes() == before
