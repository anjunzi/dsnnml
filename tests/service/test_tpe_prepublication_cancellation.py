"""Between-stage cancellation keeps the completed export unchanged."""

import os
import sqlite3

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_publication as publication
from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_order_contract import prepare_tpe_order
from dsnnml.service.tpe_stage_cancellation import (
    close_prepublication_cancellation,
    inspect_closed_prepublication_cancellation,
    inspect_prepublication_cancellation,
)
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_root_dispatch import _setup


def _fixture(tmp_path, monkeypatch):
    repo, root = _setup(tmp_path)
    bill = {"version": "tpe-export-settlement-evidence-v1", "phase": "exported", "run_id": root.name,
            "charged_seconds": 10., "remaining_seconds": 110., "reserved_epochs": 2, "settlement_performed": True}
    with repo._connect() as connection:
        repo._upsert_run(connection, {**repo.get_run(root.name), "tpe_export_settlement": bill})
    monkeypatch.setattr(publication, "_verify_source_bill", lambda *a, **k: None)
    order = repo.get_run_with_order(root.name)["order"]
    context = prepare_tpe_order(order, root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    return repo, root, publication.TPEPublicationStopRecorder(repo, request, order, bill)


@pytest.mark.parametrize("fault", ["claim", "intent", "receipt", "target", "late_intent", "already_armed"])
def test_cannot_close_over_started_or_racing_publication(tmp_path, monkeypatch, fault):
    repo, root, owner = _fixture(tmp_path, monkeypatch)
    if fault == "claim":
        with repo._connect() as connection:
            repo._upsert_run(connection, {**repo.get_run(root.name), "tpe_publication": {"phase": "publishing"}})
    elif fault == "already_armed":
        owner.arm()
    elif fault == "late_intent":
        original = repo._assert_authority

        def race(connection, observations):
            original(connection, observations)
            (root / "tpe-publication-supervision-start.json").write_text("{}")

        monkeypatch.setattr(repo, "_assert_authority", race)
    else:
        (root / {"intent": "tpe-publication-supervision-start.json", "receipt": "tpe-publication.json",
                 "target": "card.json"}[fault]).write_text("{}")
    before = repo.get_run(root.name)
    with pytest.raises(ValueError, match="unstarted"):
        close_prepublication_cancellation(repo, tmp_path, root.name, reason="stop")
    assert repo.get_run(root.name) == before


def test_close_prevents_later_owner_arm_and_owner_arm_is_locked(tmp_path, monkeypatch):
    repo, root, owner = _fixture(tmp_path, monkeypatch)
    original = owner._arm

    def locked():
        with sqlite3.connect(repo.db_path, timeout=0) as connection:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                connection.execute("BEGIN IMMEDIATE")
        return original()

    monkeypatch.setattr(owner, "_arm", locked)
    final, reused = close_prepublication_cancellation(repo, tmp_path, root.name, reason="stop")
    assert final["status"] == "canceled" and not reused
    files = _files(root)
    with pytest.raises(ValueError):
        owner.arm()
    assert _files(root) == files
    assert close_prepublication_cancellation(repo, tmp_path, root.name, reason="stop") == (final, True)


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("kind", ["root", "training", "recovery"])
def test_real_export_to_publication_gap_closes_and_reloads(tmp_path, monkeypatch, kind):
    if kind == "training":
        from dsnnml.service import tpe_training_dispatch as dispatch
        from tests.service.test_tpe_training_dispatch import _source_and_retry

        repo, source_root, root = _source_and_retry(tmp_path)
        execute = dispatch.execute_training_retry_delivery
    elif kind == "recovery":
        from dsnnml.service import tpe_delivery_dispatch as dispatch
        from tests.service.test_tpe_delivery_dispatch import _source_and_retry

        repo, source_root, root = _source_and_retry(tmp_path, monkeypatch)
        execute = dispatch.execute_delivery_retry
    else:
        from dsnnml.service import tpe_root_dispatch as dispatch

        repo, root = _setup(tmp_path)
        execute = dispatch.execute_root_delivery
    if kind != "root":
        source, source_files = repo.get_run_with_order(source_root.name), _files(source_root)
    token = CancellationToken()
    name = "settle_recovery_export_supervision" if kind == "recovery" else "settle_export_supervision"
    settle = getattr(dispatch, name)

    def cancel_after_export(*args, **kwargs):
        result = settle(*args, **kwargs)
        token.request("stop between export and publication")
        return result

    monkeypatch.setattr(dispatch, name, cancel_after_export)
    with pytest.raises(CancellationRequested):
        execute(repo, tmp_path, root.name, cancellation_token=token)
    reader = ReadOnlyRunRepository(repo.db_path)
    proof = inspect_prepublication_cancellation(reader, tmp_path, root.name)
    bill_field = "tpe_recovery_export_settlement" if kind == "recovery" else "tpe_export_settlement"
    bill = repo.get_run(root.name)[bill_field]
    final, reused = close_prepublication_cancellation(repo, tmp_path, root.name, reason=token.reason)
    assert not reused and final["status"] == "canceled" and final[bill_field] == bill
    assert final[bill_field]["phase"] == "exported" and "tpe_publication" not in final
    closed = inspect_closed_prepublication_cancellation(reader, tmp_path, root.name)
    assert closed["bill_sha256"] == proof["bill_sha256"] and closed["charged_seconds"] == proof["charged_seconds"]
    files = _files(root)
    assert close_prepublication_cancellation(repo, tmp_path, root.name, reason=token.reason) == (final, True)
    canceled = repo.get_run_with_order(root.name)
    with pytest.raises(ValueError):
        repo.reserve_retry(source=canceled, initial_run=child(canceled, "forbidden-retry"))
    assert _files(root) == files
    if kind != "root":
        assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files
