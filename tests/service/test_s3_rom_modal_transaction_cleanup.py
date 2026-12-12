"""Observe cleanup of test-owned fault transactions, not recovery authority."""

import json
import sqlite3
import sys
from contextlib import closing

import onnx  # noqa: F401 -- retain native import order
import pytest

from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service import test_s3_modal as modal
from tests.service import test_s3_modal_lifecycle as lifecycle
from tests.service import test_s3_rom_stage_retry as rom


def observe_connections(monkeypatch, owner, attribute, caller, *, fail_update=False):
    observed = []
    original = getattr(owner, attribute)

    class ObservedConnection:
        def __init__(self, connection):
            self.connection, self.closed = connection, False

        def __getattr__(self, name):
            return getattr(self.connection, name)

        def __enter__(self):
            self.connection.__enter__()
            return self

        def __exit__(self, *args):
            return self.connection.__exit__(*args)

        def execute(self, sql, *args, **kwargs):
            result = self.connection.execute(sql, *args, **kwargs)
            if fail_update and sql.lstrip().upper().startswith("UPDATE"):
                raise sqlite3.OperationalError("synthetic failure after update")
            return result

        def close(self):
            try:
                self.connection.close()
            finally:
                self.closed = True

    def observe(*args, **kwargs):
        connection = original(*args, **kwargs)
        # Only the fault function's direct handle; service transactions pass
        # through unchanged. Strong references prevent GC hiding a missing close.
        if sys._getframe(1).f_code is caller.__code__:
            connection = ObservedConnection(connection)
            observed.append(connection)
        return connection

    monkeypatch.setattr(owner, attribute, observe)
    return observed


@pytest.mark.parametrize("fail_update", [False, True])
def test_modal_remove_stop_closes_and_preserves_transaction_semantics(tmp_path, monkeypatch, fail_update):
    # Standalone NEW synthetic table: this row is not an algorithm stop proof.
    database = tmp_path / "control_plane.sqlite3"
    payload = {"ordinary_launch_authority": {"fixture": "not-a-proof"}, "keep": "unchanged"}
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("CREATE TABLE training_runs(job_id TEXT, status_json TEXT)")
        connection.execute("INSERT INTO training_runs VALUES (?, ?)", ("synthetic", json.dumps(payload)))
    observed = observe_connections(monkeypatch, sqlite3, "connect", lifecycle.remove_stop, fail_update=fail_update)
    try:
        if fail_update:
            with pytest.raises(sqlite3.OperationalError, match="synthetic failure after update"):
                lifecycle.remove_stop(tmp_path, "synthetic")
        else:
            lifecycle.remove_stop(tmp_path, "synthetic")
        with closing(sqlite3.connect(database)) as connection:
            saved = json.loads(connection.execute("SELECT status_json FROM training_runs").fetchone()[0])
        assert saved == (payload if fail_update else {"keep": "unchanged"})
        assert len(observed) == 1 and observed[0].closed
    finally:
        for connection in observed:
            connection.close()


@pytest.mark.parametrize("component", ["KrylovReducer", "BalancedTruncationReducer", "ModalTruncationCompensator"])
def test_http_fault_transaction_closes_without_relaxing_recovery(tmp_path, monkeypatch, component):
    if component == "ModalTruncationCompensator":
        case = modal.test_modal_s3_recorded_exit_resumes_only_remaining_epoch
        observed = observe_connections(monkeypatch, sqlite3, "connect", case)
    else:
        case = rom.test_rom_three_generations_require_own_receipts
        observed = observe_connections(monkeypatch, ProductionOrderRepository, "_connect", case)
    try:
        if component == "ModalTruncationCompensator":
            case(tmp_path, "stop-proof")
        else:
            case(tmp_path, monkeypatch, component, "missing")
        assert len(observed) == 1 and observed[0].closed
    finally:
        for connection in observed:
            connection.close()
