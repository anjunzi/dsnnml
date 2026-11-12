"""Two simultaneous first users, without training or external services."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from dsnnml.service.checkpoint_index import CheckpointIndex, _enable_wal


@pytest.mark.parametrize("message", ["database is locked", "disk I/O error"])
def test_wal_retry_is_bounded_and_only_for_busy(monkeypatch, message):
    now, calls = [0.], []

    class Connection:
        def execute(self, sql):
            calls.append(sql)
            raise sqlite3.OperationalError(message)

    monkeypatch.setattr("dsnnml.service.checkpoint_index.time.monotonic", lambda: now[0])
    monkeypatch.setattr("dsnnml.service.checkpoint_index.time.sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    with pytest.raises(sqlite3.OperationalError, match=message):
        _enable_wal(Connection(), timeout_seconds=0.02)
    assert len(calls) == (3 if message == "database is locked" else 1)
    assert now[0] == (0.02 if message == "database is locked" else 0.)


def test_simultaneous_first_initialization(tmp_path, monkeypatch):
    barrier = Barrier(2)
    original = CheckpointIndex._connect

    def connect(index):
        connection = original(index)
        barrier.wait(timeout=5)
        return connection

    monkeypatch.setattr(CheckpointIndex, "_connect", connect)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(CheckpointIndex, tmp_path) for _ in range(2)]
        indexes = [future.result(timeout=35) for future in futures]
    monkeypatch.setattr(CheckpointIndex, "_connect", original)
    assert [index.epoch_count() for index in indexes] == [0, 0]
    with sqlite3.connect(indexes[0].db_path) as connection:
        assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
