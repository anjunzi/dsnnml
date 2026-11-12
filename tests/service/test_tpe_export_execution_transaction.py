"""Real SQLite ancestry/rollback tests; deliberately no numerical export."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_delivery_execution as execution
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_delivery_reservation import FIELD
from tests.service.test_tpe_retry_registration import child, root


def prepared(tmp_path):
    repo = ProductionOrderRepository(tmp_path)
    source = root(repo)
    parent = child(source, "export-parent")
    repo.reserve_retry(source=source, initial_run=parent)
    repo.upsert_run({**parent, "status": "failed"})
    source = repo.get_run_with_order(parent["job_id"])
    target = child(source, "export-child")
    repo.reserve_retry(source=source, initial_run=target)
    ready = {"phase": "reserved", "run_id": target["job_id"], "remaining_seconds": 100.,
             "charged_seconds": 20., "reserved_epochs": 3}
    with repo._connect() as connection:
        repo._upsert_run(connection, {**target, "status": "running", FIELD: ready})
    workspace = tmp_path / target["job_id"]
    workspace.mkdir()
    return repo, workspace, {"root": "root", "parent": parent["job_id"], "child": target["job_id"]}


@pytest.mark.parametrize("stage", ["claim", "inspection", "settlement"])
@pytest.mark.parametrize("changed", ["root", "parent", "child"])
def test_export_rejects_changed_complete_ancestry(tmp_path, monkeypatch, stage, changed):
    repo, workspace, ids = prepared(tmp_path)

    def change():
        identifier = ids[changed]
        repo.upsert_run({**repo.get_run(identifier), "changed_during_export": True})

    capture = execution.capture_delivery_authorities
    publish = execution._publish

    def captured(*args, **kwargs):
        result = capture(*args, **kwargs)
        if stage == "claim":
            change()
        return result

    def failed_source(*args, **kwargs):
        if stage == "inspection":
            change()
        raise ValueError("owned numerical inspection failure")

    def published(path, value):
        publish(path, value)
        if stage == "settlement" and path.name == "terminal.json":
            change()

    monkeypatch.setattr(execution, "capture_delivery_authorities", captured)
    monkeypatch.setattr(execution, "_delivery_source", failed_source)
    monkeypatch.setattr(execution, "_publish", published)
    with pytest.raises(ValueError):
        execution.execute_reserved_tpe_delivery(repo, tmp_path, workspace.name)
    expected = "reserved" if stage == "claim" else "executing"
    assert repo.get_run(workspace.name)[FIELD]["phase"] == expected
    assert (workspace / "tpe-delivery").exists() == (stage != "claim")
    if stage != "claim":
        with pytest.raises(ValueError, match="unused reserved"):
            execution.execute_reserved_tpe_delivery(repo, tmp_path, workspace.name)


@pytest.mark.parametrize("point", [None, "tpe_before_export_claim_commit", "tpe_before_export_settlement_commit"])
def test_export_sql_cancellation_rolls_back_without_refunding_claim(tmp_path, monkeypatch, point):
    repo, workspace, ids = prepared(tmp_path)
    before = [repo.get_run(ids[name]) for name in ("root", "parent")]

    def failed_source(*args, **kwargs):
        raise ValueError("owned numerical failure")

    class Cancel(CancellationToken):
        def raise_if_requested(self, phase=None):
            if point is not None and phase == point:
                raise CancellationRequested("owned SQL cancellation", phase)
            return super().raise_if_requested(phase)

    monkeypatch.setattr(execution, "_delivery_source", failed_source)
    with pytest.raises(CancellationRequested if point == "tpe_before_export_claim_commit" else ValueError) as raised:
        execution.execute_reserved_tpe_delivery(repo, tmp_path, workspace.name, cancellation_token=Cancel())
    expected = "reserved" if point == "tpe_before_export_claim_commit" else "executing" if point else "failed"
    assert repo.get_run(workspace.name)[FIELD]["phase"] == expected
    if point == "tpe_before_export_settlement_commit":
        assert "SQL cancellation" in raised.value.tpe_export_settlement_error
    assert [repo.get_run(ids[name]) for name in ("root", "parent")] == before
