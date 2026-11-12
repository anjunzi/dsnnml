"""Durable cancellation never rewrites the live accounting authority."""

import os
import sqlite3

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_cancellation as cancellation
from dsnnml.service import tpe_root_dispatch as dispatch
from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_root_dispatch import _setup


def _setup_contract(tmp_path, seeded):
    if seeded:
        from tests.service.test_tpe_seed_root_execution import registered_root
        return registered_root(tmp_path), tmp_path / "run"
    return _setup(tmp_path)


@pytest.mark.parametrize("seeded", [False, True])
def test_request_is_first_reason_idempotent_and_restart_visible(tmp_path, monkeypatch, seeded):
    repo, root = _setup_contract(tmp_path, seeded)
    before = repo.get_run(root.name)
    publish = cancellation._publish

    def locked(path, value):
        with sqlite3.connect(repo.db_path, timeout=0) as connection:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                connection.execute("BEGIN IMMEDIATE")
        return publish(path, value)

    monkeypatch.setattr(cancellation, "_publish", locked)
    first = cancellation.request_tpe_cancellation(repo, tmp_path, root.name, reason="first")
    files = _files(root)
    second = cancellation.request_tpe_cancellation(repo, tmp_path, root.name, reason="later")
    assert not first["reused"] and second == {"request": first["request"], "reused": True}
    token = cancellation.DurableTPECancellation(repo, tmp_path, root.name)
    assert token.is_requested and token.reason == "first"
    with pytest.raises(CancellationRequested):
        token.raise_if_requested("owner_restarted")
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("fault", ["pending", "failed", "succeeded", "canceled", "order", "bad_receipt", "reason"])
@pytest.mark.parametrize("seeded", [False, True])
def test_invalid_or_terminal_request_never_changes_authority(tmp_path, fault, seeded):
    repo, root = _setup_contract(tmp_path, seeded)
    if fault in {"pending", "failed", "succeeded", "canceled"}:
        with repo._connect() as connection:
            repo._upsert_run(connection, {**repo.get_run(root.name), "status": fault})
    elif fault == "order":
        (root / "order.json").write_text("{}")
    elif fault == "bad_receipt":
        (root / "cancel-request.json").write_text("{}")
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        cancellation.request_tpe_cancellation(repo, tmp_path, root.name, reason="x" * 1025 if fault == "reason" else "stop")
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("stage", ["export", "publication", "success"])
def test_real_lifecycle_observes_durable_request_without_inmemory_signal(tmp_path, monkeypatch, stage):
    repo, root = _setup(tmp_path)
    if stage != "success":
        name = "settle_export_supervision" if stage == "export" else "settle_publication_supervision"
        settle = getattr(dispatch, name)

        def request_after_settlement(*args, **kwargs):
            result = settle(*args, **kwargs)
            before = repo.get_run(root.name)
            cancellation.request_tpe_cancellation(repo, tmp_path, root.name, reason="durable stop")
            assert repo.get_run(root.name) == before
            return result

        monkeypatch.setattr(dispatch, name, request_after_settlement)
    final = execute_tpe_lifecycle(repo, tmp_path, root.name)
    assert final["status"] == ("succeeded" if stage == "success" else "canceled")
    if stage == "export":
        assert final["tpe_export_settlement"]["phase"] == "exported" and "tpe_publication" not in final
    elif stage == "publication":
        assert final["tpe_publication_settlement"]["phase"] == "published" and "tpe_completion" not in final
    files = _files(root)
    with pytest.raises(ValueError, match="actual running"):
        cancellation.request_tpe_cancellation(repo, tmp_path, root.name, reason="too late")
    assert repo.get_run(root.name) == final and _files(root) == files
