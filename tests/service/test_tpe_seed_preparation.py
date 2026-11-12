"""Actual stopped CPU source preparation and one-shot failed import settlement."""

import json
import os

import pytest

from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_seed_authority import SEED_RETRY_FIELD
from dsnnml.service.tpe_seed_preparation import prepare_seeded_retry
from dsnnml.service.tpe_seed_preparation_failure import (
    close_seeded_preparation_failure,
    inspect_seeded_preparation_failure,
)
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_authority import owned
from tests.service.test_tpe_seed_retry_plan import _partial_seed_worker


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU source")
def test_lifecycle_closes_import_failure_without_training_or_delivery(tmp_path, monkeypatch):
    from dsnnml.service import tpe_seed_retry_lifecycle as lifecycle

    repository = owned(tmp_path, real=True, worker=_partial_seed_worker)
    source, files = repository.get_run_with_order("run"), _files(tmp_path / "run")
    original = OSError("injected preparation error")
    def fail(*args, **kwargs):
        raise original
    monkeypatch.setattr("dsnnml.service.tpe_seed_preparation.import_seeded_search", fail)
    monkeypatch.setattr(lifecycle, "execute_owned_seeded_retry", lambda *a, **k: pytest.fail("training dispatched"))
    with pytest.raises(OSError) as caught:
        lifecycle.execute_seeded_retry_lifecycle(repository, tmp_path, "run", "child")
    assert caught.value is original
    assert original.seeded_preparation_closed_run == repository.get_run("child")
    assert repository.get_run("child")["status"] == "failed"
    assert not list((tmp_path / "child").rglob("*.onnx"))
    assert repository.get_run_with_order("run") == source and _files(tmp_path / "run") == files


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU source")
def test_uncommitted_preparation_receipt_cannot_be_replaced_or_accepted(tmp_path, monkeypatch):
    repository = owned(tmp_path, real=True, worker=_partial_seed_worker)
    reserve_seeded_retry(repository, tmp_path, "run", "child")
    upsert = repository._upsert_run

    def fail_commit(connection, value):
        if value.get(SEED_RETRY_FIELD, {}).get("phase") == "prepared":
            raise OSError("injected database commit failure")
        return upsert(connection, value)

    monkeypatch.setattr(repository, "_upsert_run", fail_commit)
    with pytest.raises(OSError, match="database commit") as caught:
        prepare_seeded_retry(repository, tmp_path, "run", "child")
    assert caught.value.seeded_preparation_settlement_error
    assert repository.get_run("child")[SEED_RETRY_FIELD]["phase"] == "preparing"
    receipt = tmp_path / "child/seeded-tpe-preparation-terminal.json"
    assert json.loads(receipt.read_text())["terminal"]["phase"] == "prepared"
    before = _files(tmp_path / "child")
    with pytest.raises(ValueError, match="committed"):
        inspect_seeded_preparation_failure(repository, tmp_path, "child")
    with pytest.raises(OrderConflictError):
        prepare_seeded_retry(repository, tmp_path, "run", "child")
    assert _files(tmp_path / "child") == before


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU source")
@pytest.mark.parametrize("mode", ["success", "import_failure", "source_changed"])
def test_single_use_preparation_and_failure_retention(tmp_path, monkeypatch, mode):
    repository = owned(tmp_path, real=True, worker=_partial_seed_worker)
    reservation = reserve_seeded_retry(repository, tmp_path, "run", "child")
    source = repository.get_run_with_order("run")
    before = _files(tmp_path / "run")
    _forbid_writes(monkeypatch)
    if mode == "import_failure":
        def fail(*args, **kwargs):
            assert repository.get_run("child")[SEED_RETRY_FIELD]["phase"] == "preparing"
            partial = tmp_path / "child/tpe"
            partial.mkdir()
            (partial / "partial.txt").write_text("injected partial import")
            raise OSError("owned import failure")
        monkeypatch.setattr("dsnnml.service.tpe_seed_preparation.import_seeded_search", fail)
    elif mode == "source_changed":
        with (tmp_path / "data.npz").open("ab") as stream:
            stream.write(b"changed")
    if mode == "success":
        result = prepare_seeded_retry(repository, tmp_path, "run", "child")
        assert result["phase"] == "prepared" and result["import"]["import_verified"]
        assert result["reserved_epochs"] == reservation["reserved_epochs"] == 3
        assert result["import"]["historical_reserved_epochs"] == 2
        assert result["charged_seconds"] > reservation["charged_seconds"]
        assert result["remaining_seconds"] < reservation["remaining_seconds"]
        assert not result["recovery_authorized"]
    else:
        with pytest.raises((OSError, ValueError)):
            prepare_seeded_retry(repository, tmp_path, "run", "child")
        result = repository.get_run("child")[SEED_RETRY_FIELD]
        assert result["phase"] == "preparation_failed" and result["reserved_epochs"] == 3
        assert result["preparation_elapsed_seconds"] >= 0
    child_files = _files(tmp_path / "child")
    if mode == "import_failure":
        evidence = inspect_seeded_preparation_failure(repository, tmp_path, "child")
        assert evidence["charged_seconds"] == result["charged_seconds"]
        assert evidence["reserved_epochs"] == 3
        assert not evidence["recovery_authorized"] and not evidence["partial_import_reuse_authorized"]
    else:
        with pytest.raises(ValueError):
            inspect_seeded_preparation_failure(repository, tmp_path, "child")
    assert _files(tmp_path / "child") == child_files
    with pytest.raises(OrderConflictError):
        prepare_seeded_retry(repository, tmp_path, "run", "child")
    assert repository.get_run("child")[SEED_RETRY_FIELD] == result
    assert _files(tmp_path / "child") == child_files
    assert _files(tmp_path / "run") == before and repository.get_run_with_order("run") == source
    if mode == "import_failure":
        assert (tmp_path / "child/tpe/partial.txt").read_text() == "injected partial import"
    elif mode == "source_changed":
        assert not (tmp_path / "child/tpe").exists()
    if mode == "import_failure":
        final, reused = close_seeded_preparation_failure(repository, tmp_path, "child", error="owned import failure")
        assert final["status"] == "failed" and not reused
        assert close_seeded_preparation_failure(repository, tmp_path, "child", error="owned import failure") == (final, True)
        closed_files = _files(tmp_path / "child")
        inspect_seeded_preparation_failure(repository, tmp_path, "child", _closed=True)
        assert _files(tmp_path / "child") == closed_files
        directory = tmp_path / "child/seeded-tpe-preparation-failure-completion"
        for name in ("run.json", "entry.json"):
            path = directory / name
            saved = path.read_bytes()
            changed = json.loads(saved)
            if name == "entry.json":
                changed["evidence"]["reserved_epochs"] += 1
            else:
                changed["error"] = "changed closed snapshot"
            path.write_text(json.dumps(changed))
            with pytest.raises(ValueError):
                inspect_seeded_preparation_failure(repository, tmp_path, "child", _closed=True)
            path.write_bytes(saved)
        receipt = tmp_path / "child/seeded-tpe-preparation-terminal.json"
        receipt.write_text("{}")
        with pytest.raises(ValueError):
            inspect_seeded_preparation_failure(repository, tmp_path, "child", _closed=True)
