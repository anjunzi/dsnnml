"""Explicitly close test-owned fault handles; retain strict recovery denial."""

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import onnx  # noqa: F401 -- retain qualified native import order
import pytest

from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service import test_s3_identification_retry as identification
from tests.service import test_s3_identification_stage_http as stage
from tests.service import test_s3_projection_stage_retry as projection
from tests.service.test_s3_rom_modal_transaction_cleanup import observe_connections


@pytest.mark.parametrize("unknown", [False, True])
@pytest.mark.parametrize("fail_update", [False, True])
def test_change_stop_closes_and_preserves_transaction(tmp_path, monkeypatch, unknown, fail_update):
    # New synthetic table only; this payload is NOT service recovery authority.
    database = tmp_path / "fault.sqlite3"
    payload = {"pod_launch_authority": {"owner": {"sha256": "synthetic-not-a-proof"}}, "keep": True}
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("CREATE TABLE records (payload TEXT)")
        connection.execute("INSERT INTO records VALUES (?)", (json.dumps(payload),))

    repository = SimpleNamespace(
        _connect=lambda: sqlite3.connect(database),
        _run_with_order=lambda connection, source: {
            "run": json.loads(connection.execute("SELECT payload FROM records").fetchone()[0])},
        _upsert_run=lambda connection, value: connection.execute(
            "UPDATE records SET payload=?", (json.dumps(value),)),
    )
    api = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(manager=SimpleNamespace(_orders=repository))))
    observed = observe_connections(monkeypatch, repository, "_connect", identification.change_stop,
                                   fail_update=fail_update)
    try:
        if fail_update:
            with pytest.raises(sqlite3.OperationalError, match="synthetic failure after update"):
                identification.change_stop(api, "synthetic", unknown=unknown)
        else:
            identification.change_stop(api, "synthetic", unknown=unknown)
        expected = json.loads(json.dumps(payload))
        if not fail_update:
            if unknown:
                expected["pod_launch_authority"]["owner"]["sha256"] = "0" * 64
            else:
                expected.pop("pod_launch_authority")
        with closing(sqlite3.connect(database)) as connection:
            assert json.loads(connection.execute("SELECT payload FROM records").fetchone()[0]) == expected
        assert len(observed) == 1 and observed[0].closed
    finally:
        for connection in observed:
            connection.close()


@pytest.mark.parametrize("fault", ["identification_stop", "stage_only", "ancestor_stop", "middle_unreturned"])
def test_http_stop_fault_handles_close_and_recovery_stays_denied(tmp_path, monkeypatch, fault):
    if fault == "identification_stop":
        caller = identification.change_stop
    elif fault == "stage_only":
        caller = stage.test_production_completed_stage_is_verifiable_but_not_a_retry_permit
    else:
        caller = projection.test_three_generations_keep_dedicated_stop_and_original_artifact
    observed = observe_connections(monkeypatch, ProductionOrderRepository, "_connect", caller)
    try:
        if fault == "identification_stop":
            identification.test_invalid_identification_source_refused_without_new_run(tmp_path, monkeypatch, "missing_stop")
        elif fault == "stage_only":
            caller(tmp_path, monkeypatch)
        else:
            caller(tmp_path, monkeypatch, fault)
        assert len(observed) == 1 and observed[0].closed
    finally:
        for connection in observed:
            connection.close()
