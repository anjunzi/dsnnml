"""Actual verified completion, consumed failure accounting and immutable reload."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_seed_root_finalization as finalization
from dsnnml.service.order_repository import AuthorityChangedError, ReadOnlyRunRepository
from dsnnml.service.tpe_seed_root_completion_verification import (
    ROOT_VERIFICATION_FIELD,
    execute_owned_root_completion_verification,
)
from dsnnml.service.tpe_seed_root_finalization import (
    ROOT_COMPLETION_FIELD,
    ROOT_FINALIZATION_FIELD,
    finalize_verified_root_run,
    load_completed_root_run,
)
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_root_completion import published_root


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned CPU verified finalization")
@pytest.mark.parametrize("mode", ["success", "cancel", "race"])
def test_verified_finalization_is_consumed_and_reloads(tmp_path, monkeypatch, mode):
    # Full lifecycle revalidation is the subject here, not a 120-second edge.
    # Keep data, candidate count and epochs identical; allow CPU-load variance.
    repository = published_root(tmp_path, monkeypatch, timeout_seconds=300)
    execute_owned_root_completion_verification(repository, tmp_path, "run")
    _forbid_writes(monkeypatch)
    root = tmp_path / "run"
    before = repository.get_run_with_order("run")
    bill = before["run"][ROOT_VERIFICATION_FIELD]
    files = _files(root)
    token = CancellationToken()
    upsert = repository._upsert_run
    if mode == "cancel":
        def cancel_commit(connection, value):
            upsert(connection, value)
            if value.get("status") == "succeeded":
                token.request("cancel verified success before commit")
        monkeypatch.setattr(repository, "_upsert_run", cancel_commit)
    if mode == "race":
        inspect = finalization.inspect_root_completion_verification
        calls = []
        def concurrent_change(*args, **kwargs):
            result = inspect(*args, **kwargs)
            calls.append(True)
            if len(calls) == 2:
                with repository._connect() as connection:
                    upsert(connection, {**repository.get_run("run"), "maintenance_note": "concurrent change"})
            return result
        monkeypatch.setattr(finalization, "inspect_root_completion_verification", concurrent_change)
    if mode == "success":
        final, already = finalize_verified_root_run(repository, tmp_path, "run")
        assert not already and final["status"] == "succeeded" and final["acceptance_status"] == "failed"
        assert final[ROOT_COMPLETION_FIELD]["version"] == "seeded-tpe-root-completion-v1"
        assert final[ROOT_VERIFICATION_FIELD] == bill
        cost = final[ROOT_FINALIZATION_FIELD]
        assert cost["phase"] == "completed" and cost["elapsed_seconds"] > 0
        assert cost["charged_seconds"] == bill["charged_seconds"] + cost["elapsed_seconds"]
        assert cost["remaining_seconds"] == bill["remaining_seconds"] - cost["elapsed_seconds"]
        reader = ReadOnlyRunRepository(repository.db_path)
        completed_files = _files(root)
        assert load_completed_root_run(reader, tmp_path, "run")["run"] == final
        assert finalize_verified_root_run(repository, tmp_path, "run") == (final, True)
        assert _files(root) == completed_files and repository.get_run("run") == final
    else:
        with pytest.raises(CancellationRequested if mode == "cancel" else AuthorityChangedError) as failure:
            finalize_verified_root_run(repository, tmp_path, "run", cancellation_token=token)
        run = repository.get_run("run")
        assert run["status"] == "running" and ROOT_COMPLETION_FIELD not in run and run[ROOT_VERIFICATION_FIELD] == bill
        cost = run[ROOT_FINALIZATION_FIELD]
        if mode == "cancel":
            assert cost == failure.value.seeded_root_finalization and cost["phase"] == "canceled"
            assert cost["charged_seconds"] == bill["charged_seconds"] + cost["elapsed_seconds"]
            assert cost["remaining_seconds"] < bill["remaining_seconds"] and cost["files_may_exist"]
        else:
            assert cost["phase"] == "finalizing" and run["maintenance_note"] == "concurrent change"
            assert failure.value.seeded_root_finalization_error
        orphaned = _files(root / "seeded-tpe-root-completion")
        assert set(orphaned) == {"card.json", "entry.json", "run.json"}
        with pytest.raises(ValueError, match="consumed"):
            finalize_verified_root_run(repository, tmp_path, "run")
        with pytest.raises(ValueError):
            load_completed_root_run(ReadOnlyRunRepository(repository.db_path), tmp_path, "run")
        assert _files(root / "seeded-tpe-root-completion") == orphaned and repository.get_run("run") == run
    assert {k: v for k, v in _files(root).items() if not k.replace("\\", "/").startswith("seeded-tpe-root-completion/")} == files
    if mode == "success":
        model = root / "onnx/blackbox_step.onnx"
        model.write_bytes(model.read_bytes() + b"changed after metered completion")
        changed = _files(root)
        with pytest.raises(ValueError):
            load_completed_root_run(reader, tmp_path, "run")
        assert _files(root) == changed and repository.get_run("run") == final
