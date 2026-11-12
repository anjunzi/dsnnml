"""Exercise terminal ownership through the single lifecycle interface."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service import tpe_lifecycle as lifecycle
from dsnnml.service import tpe_root_dispatch as root_dispatch
from dsnnml.service.tpe_completion import load_completed_tpe_run
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_lifecycle import TPELifecycleUnresolved, execute_tpe_lifecycle
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_root_dispatch import _fail_export, _fail_publication, _setup
from tests.service.test_tpe_supervision import _crashed


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("mode", ["success", "export", "publication", "cancel", "unknown", "training", "recovery"])
def test_real_lifecycle_owns_terminal_or_retains_unresolved(tmp_path, monkeypatch, mode):
    if mode == "training":
        from tests.service.test_tpe_training_dispatch import _source_and_retry

        repo, source_root, root = _source_and_retry(tmp_path)
    elif mode == "recovery":
        from tests.service.test_tpe_delivery_dispatch import _source_and_retry

        repo, source_root, root = _source_and_retry(tmp_path, monkeypatch)
    else:
        repo, root = _setup(tmp_path)
    if mode in {"training", "recovery"}:
        source, source_files = repo.get_run_with_order(source_root.name), _files(source_root)
    token = CancellationToken()
    if mode in {"export", "publication"}:
        monkeypatch.setattr(root_dispatch, "_" + mode + "_worker", _fail_export if mode == "export" else _fail_publication)
    elif mode == "unknown":
        monkeypatch.setattr(root_dispatch, "_search_worker", _crashed)
    elif mode == "cancel":
        settle = root_dispatch.settle_export_supervision

        def cancel_after_export(*args, **kwargs):
            result = settle(*args, **kwargs)
            token.request("cancel after export")
            return result

        monkeypatch.setattr(root_dispatch, "settle_export_supervision", cancel_after_export)
    if mode == "unknown":
        with pytest.raises(TPELifecycleUnresolved) as raised:
            execute_tpe_lifecycle(repo, tmp_path, root.name, cancellation_token=token)
        assert raised.value.execution_error is not None and raised.value.closure_error is not None
        assert repo.get_run(root.name)["status"] == "running"
        assert (root / "tpe-supervised-exit.json").is_file()
    else:
        final = execute_tpe_lifecycle(repo, tmp_path, root.name, cancellation_token=token)
        assert final == repo.get_run(root.name)
        expected = "canceled" if mode == "cancel" else "failed" if mode in {"export", "publication"} else "succeeded"
        assert final["status"] == expected
        if expected == "succeeded":
            assert load_completed_tpe_run(repo, tmp_path, root.name)["run"] == final
        elif mode == "cancel":
            assert final["tpe_export_settlement"]["phase"] == "exported"
            assert "tpe_publication" not in final
    files, before = _files(root), repo.get_run(root.name)
    with pytest.raises(ValueError):
        execute_tpe_lifecycle(repo, tmp_path, root.name)
    assert _files(root) == files and repo.get_run(root.name) == before
    if mode in {"training", "recovery"}:
        assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files


@pytest.mark.parametrize("fault", ["pending", "device", "contract", "used"])
def test_rejected_lifecycle_entry_never_writes(tmp_path, fault):
    repo, root = _setup(tmp_path)
    run = repo.get_run(root.name)
    if fault == "used":
        (root / "tpe-supervision-start.json").write_text("{}")
    else:
        key, value = {"pending": ("status", "pending"), "device": ("device", "cuda"),
                      "contract": ("internal_execution_contract", "other")}[fault]
        with repo._connect() as connection:
            repo._upsert_run(connection, {**run, key: value})
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        execute_tpe_lifecycle(repo, tmp_path, root.name)
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("fault", ["stale_status", "extra_metadata", "missing_status", "wrong_order",
                                 "late_status", "late_order", "late_intent", "late_authority"])
def test_preflight_rejects_inconsistent_or_changing_evidence_without_dispatch(tmp_path, monkeypatch, fault):
    repo, root = _setup(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid preflight dispatched a worker")

    monkeypatch.setattr(root_dispatch, "execute_root_delivery", forbidden)
    if fault == "stale_status":
        (root / "status.json").write_bytes(_bytes({**repo.get_run(root.name), "status": "pending"}))
    elif fault == "extra_metadata":
        (root / "status.json").write_bytes(_bytes({**repo.get_run(root.name), "unexpected": True}))
    elif fault == "missing_status":
        (root / "status.json").unlink()
    elif fault == "wrong_order":
        (root / "order.json").write_text("{}")
    elif fault == "late_authority":
        prepare = lifecycle.prepare_tpe_order

        def change_after_compile(*args, **kwargs):
            result = prepare(*args, **kwargs)
            with repo._connect() as connection:
                repo._upsert_run(connection, {**repo.get_run(root.name), "owner_changed": True})
            return result

        monkeypatch.setattr(lifecycle, "prepare_tpe_order", change_after_compile)
    else:
        check = lifecycle.check_delivery_authorities

        def change_after_check(*args, **kwargs):
            check(*args, **kwargs)
            if fault == "late_intent":
                (root / "tpe-supervision-start.json").write_text("{}")
            else:
                path = root / ("status.json" if fault == "late_status" else "order.json")
                path.write_bytes(path.read_bytes() + b" ")

        monkeypatch.setattr(lifecycle, "check_delivery_authorities", change_after_check)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises((ValueError, OSError)):
        execute_tpe_lifecycle(repo, tmp_path, root.name)
    # Only explicitly injected concurrent-owner changes may differ.
    if not fault.startswith("late_"):
        assert repo.get_run(root.name) == before and _files(root) == files
    assert not (root / "tpe").exists()
    assert repo.get_run(root.name)["status"] == "running"
