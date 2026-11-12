"""Owned data worker, separate from training and admission authority."""

import os
import threading
import time

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_data_preview as preview
from dsnnml.service.job_manager import JobManager
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_supervision import prepared


@pytest.mark.skipif(os.name != "nt", reason="Windows owned preview interruption")
@pytest.mark.parametrize("interruption", ["timeout", "cancel"])
def test_real_inflight_preview_stop_releases_slot(tmp_path, monkeypatch, interruption):
    manager = JobManager(tmp_path)
    try:
        order, _, root = prepared(tmp_path)
        files = _files(root)
        ready = tmp_path / "preview-entered.txt"
        token = CancellationToken()
        receipts = []
        real_supervisor = preview.run_owned_preview

        def supervised(command, **kwargs):
            # Run the real main/request parser, but pause its data reader after
            # the stdin containment gate; do not simulate the exit receipt.
            code = (
                "import sys,time; from pathlib import Path; "
                "from dsnnml.service import tpe_data_preview as p; "
                "original=p._inspect_data; "
                "p._inspect_data=lambda *a: (Path(sys.argv[2]).write_text('entered'), "
                "time.sleep(40), original(*a))[-1]; p.main()"
            )
            finished = threading.Event()

            def cancel_after_entry():
                deadline = time.monotonic() + 25
                while not finished.wait(.02) and time.monotonic() < deadline:
                    if ready.exists():
                        token.request("cancel running data preview")
                        return

            watcher = threading.Thread(target=cancel_after_entry, daemon=True)
            if interruption == "cancel":
                watcher.start()
            try:
                receipt = real_supervisor(
                    [command[0], "-B", "-c", code, command[-1], str(ready)], **kwargs)
                receipts.append(receipt)
                return receipt
            finally:
                finished.set()
                if interruption == "cancel":
                    watcher.join(timeout=2)
                    assert not watcher.is_alive()

        with monkeypatch.context() as scoped:
            scoped.setattr(preview, "run_owned_preview", supervised)
            with pytest.raises(TimeoutError if interruption == "timeout" else CancellationRequested):
                preview.inspect_isolated(manager, order, timeout_seconds=15 if interruption == "timeout" else 35,
                                         cancellation_token=token)
        assert ready.read_text() == "entered"
        assert len(receipts) == 1 and receipts[0]["tree"]["active_processes"] == 0
        assert receipts[0]["timed_out"] is (interruption == "timeout")
        assert receipts[0]["canceled"] is (interruption == "cancel")
        assert not preview._FENCED.is_set()
        # A fresh actual data observation proves slot reuse after termination.
        report = preview.inspect_isolated(manager, order)
        assert report["data_validation"] == "observed_valid"
        assert report["process_observation"]["tree"]["active_processes"] == 0
        assert _files(root) == files and not manager._orders.list_runs()
        assert not manager._futures and not manager._cancel_tokens
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Windows owned preview")
@pytest.mark.parametrize("fault", [None, "data", "cancel"])
def test_owned_data_preview_without_registration(tmp_path, fault):
    manager = JobManager(tmp_path)
    try:
        order, _, root = prepared(tmp_path)
        token = CancellationToken()
        if fault == "data":
            (tmp_path / "data.npz").write_bytes(b"invalid archive")
        if fault == "cancel":
            token.request("stop before spawn")
        files = _files(root)
        if fault:
            with pytest.raises(CancellationRequested if fault == "cancel" else ValueError):
                preview.inspect_isolated(manager, order, cancellation_token=token)
        else:
            report = preview.inspect_isolated(manager, order, cancellation_token=token)
            assert report["data_validation"] == "observed_valid" and not report["dispatch_authorized"]
            assert report["inspection_mode"] == "owned_process"
            assert report["write_scope"] == "temporary_report_only" and not report["persistent_state_modified"]
            assert report["process_observation"]["tree"]["active_processes"] == 0
        assert _files(root) == files and not manager._orders.list_runs()
    finally:
        manager.shutdown()


def test_unknown_worker_exit_fences_further_local_previews(tmp_path, monkeypatch):
    import threading

    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        monkeypatch.setattr(preview, "preview", lambda *args: {"runtime_versions": {}})
        monkeypatch.setattr(preview, "_FENCED", threading.Event())
        calls = []

        def unknown(*args, **kwargs):
            calls.append(1)
            raise preview.PreviewOwnershipUnknown("unknown owned exit")

        monkeypatch.setattr(preview, "run_owned_preview", unknown)
        for _ in range(2):
            with pytest.raises(preview.PreviewOwnershipUnknown):
                preview.inspect_isolated(manager, order)
        assert len(calls) == 1 and not manager._orders.list_runs()
    finally:
        manager.shutdown()


@pytest.mark.parametrize("fault", ["timeout", "binding", "busy"])
def test_preview_rejects_bad_observation_or_contention(tmp_path, monkeypatch, fault):
    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        monkeypatch.setattr(preview, "preview", lambda *args: {"dispatch_authorized": False, "runtime_versions": {}})

        def run(command, **kwargs):
            from pathlib import Path

            Path(command[-1]).write_text('{"request_sha256":"wrong","data":{}}')
            return {"timed_out": fault == "timeout", "tree": {"exitcode": 0}}

        monkeypatch.setattr(preview, "run_owned_preview", run)
        if fault == "busy":
            preview._SLOT.acquire()
        try:
            with pytest.raises(TimeoutError if fault == "timeout" else ValueError):
                preview.inspect_isolated(manager, order)
        finally:
            if fault == "busy":
                preview._SLOT.release()
        assert not manager._orders.list_runs()
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Real owned child dependency gate")
def test_child_dependency_mismatch_rejects_before_data_read(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        order, _, root = prepared(tmp_path)
        marker = tmp_path / "unexpected-data-read.txt"
        files = _files(root)
        actual_supervisor = preview.run_owned_preview
        stopped = []

        def mismatched(command, **kwargs):
            code = (
                "import sys; from pathlib import Path; "
                "from dsnnml.service import tpe_data_preview as p; "
                "original=p._dependency_versions; "
                "p._dependency_versions=lambda:dict(original(),torch='mismatch'); "
                "p._inspect_data=lambda *a:Path(sys.argv[2]).write_text('unexpected'); p.main()"
            )
            result = actual_supervisor([command[0], "-B", "-c", code, command[-1], str(marker)], **kwargs)
            stopped.append(result)
            return result

        monkeypatch.setattr(preview, "run_owned_preview", mismatched)
        with pytest.raises(ValueError, match="rejected input or failed"):
            preview.inspect_isolated(manager, order)
        assert len(stopped) == 1 and stopped[0]["tree"]["active_processes"] == 0
        assert stopped[0]["tree"]["exitcode"] != 0
        assert not marker.exists() and _files(root) == files
        assert not manager._orders.list_runs() and not preview._FENCED.is_set()
    finally:
        manager.shutdown()


def test_parent_rejects_report_with_different_runtime_versions(tmp_path, monkeypatch):
    import hashlib
    import json
    from pathlib import Path

    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        monkeypatch.setattr(preview, "preview", lambda *a: {"runtime_versions": {"torch": "expected"}})

        def report(command, **kwargs):
            raw = kwargs["request"]
            assert json.loads(raw)["runtime_versions"] == {"torch": "expected"}
            Path(command[-1]).write_text(json.dumps({"request_sha256": hashlib.sha256(raw).hexdigest(),
                "runtime_versions": {"torch": "different"}, "data": {}}))
            return {"tree": {"exitcode": 0}, "timed_out": False}

        monkeypatch.setattr(preview, "run_owned_preview", report)
        with pytest.raises(ValueError, match="report binding differs"):
            preview.inspect_isolated(manager, order)
        assert not manager._orders.list_runs()
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Actual child policy recheck")
def test_child_rechecks_operator_roots_before_data_read(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        approved = tmp_path / "approved"
        approved.mkdir()
        marker = tmp_path / "unauthorized-data-read.txt"
        actual = preview.run_owned_preview
        # Bypass only the parent check to prove the child independently rejects.
        monkeypatch.setattr(preview, "authorize_order_data", lambda *a: None)

        def observe(command, **kwargs):
            code = ("import sys; from pathlib import Path; from dsnnml.service import tpe_data_preview as p; "
                    "p._inspect_data=lambda *a:Path(sys.argv[2]).write_text('unexpected'); p.main()")
            return actual([command[0], "-B", "-c", code, command[-1], str(marker)], **kwargs)

        monkeypatch.setattr(preview, "run_owned_preview", observe)
        with pytest.raises(ValueError, match="rejected input or failed"):
            preview.inspect_isolated(manager, order, allowed_roots=[approved])
        assert not marker.exists() and not manager._orders.list_runs()
    finally:
        manager.shutdown()
