"""Fault injection must close its owned SQLite handle, even before GC."""

import sys

import onnx  # noqa: F401 -- retain native library import order
import pytest

from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service import test_s3_dmd_stage_retry as entry


@pytest.mark.parametrize("case,fault", [
    (entry.test_dmd_repeated_delivery_failure_needs_own_stage_receipt, "missing"),
    (entry.test_dmd_unowned_or_changed_source_refuses_without_refit, "stop_proof"),
])
def test_dmd_fault_transaction_is_explicitly_closed(tmp_path, monkeypatch, case, fault):
    observed = []
    original = ProductionOrderRepository._connect

    class ObservedConnection:
        def __init__(self, connection):
            self.connection = connection
            self.closed = False

        def __getattr__(self, name):
            return getattr(self.connection, name)

        def __enter__(self):
            self.connection.__enter__()
            return self

        def __exit__(self, *args):
            return self.connection.__exit__(*args)

        def close(self):
            try:
                self.connection.close()
            finally:
                self.closed = True

    def observe(repository):
        connection = original(repository)
        # Observe only the test's direct fault transaction, not service-owned
        # connections. Keep a strong reference so GC cannot hide missing close.
        if sys._getframe(1).f_code is case.__code__:
            connection = ObservedConnection(connection)
            observed.append(connection)
        return connection

    monkeypatch.setattr(ProductionOrderRepository, "_connect", observe)
    try:
        case(tmp_path, monkeypatch, fault)
        assert len(observed) == 1
        assert observed[0].closed, "fault transaction relied on garbage collection"
    finally:
        for connection in observed:
            connection.close()
