"""Durable supervisor intent/exit arbitration; no training or policy approval."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from dsnnml.service import cnn_control_preview_owner as owner


def stopped():
    return {"tree": {"backend": "windows_job_object", "active_processes": 0, "total_processes": 1,
                     "child_pid": 123, "supervisor_pid": 456, "exitcode": 0},
            "timed_out": False, "elapsed_seconds": .1}


def invoke(root):
    return owner.run_persistent_control_preview(root, ["test-only"], request=b"request", timeout=5)


def test_success_retains_receipt_and_releases_only_active_pointer(tmp_path, monkeypatch):
    monkeypatch.setattr(owner, "run_owned_preview", lambda *a, **k: stopped())
    assert invoke(tmp_path) == stopped()
    assert not (tmp_path / "active.json").exists()
    receipts = list(tmp_path.glob("*.exit.json"))
    assert len(receipts) == 1
    before = receipts[0].read_bytes()
    invoke(tmp_path)
    assert receipts[0].read_bytes() == before
    assert len(list(tmp_path.glob("*.exit.json"))) == 2


def test_unknown_exit_blocks_reopened_instance(tmp_path, monkeypatch):
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        raise owner.PreviewOwnershipUnknown("injected")
    monkeypatch.setattr(owner, "run_owned_preview", fail)
    with pytest.raises(owner.PreviewOwnershipUnknown, match="injected"):
        invoke(tmp_path)
    original = (tmp_path / "active.json").read_bytes()
    with pytest.raises(owner.PreviewOwnershipUnknown, match="persistent"):
        invoke(tmp_path)
    assert calls == [1] and (tmp_path / "active.json").read_bytes() == original


@pytest.mark.parametrize("damage", ["partial", "wrong_request", "active_child", "bool_elapsed"])
def test_invalid_stopped_receipt_never_clears_marker(tmp_path, monkeypatch, damage):
    monkeypatch.setattr(owner, "run_owned_preview", lambda *a, **k: stopped())
    original_reconcile = owner._reconcile
    def interrupt(root):
        if (root / "active.json").exists():
            raise SystemExit("after receipt before release")
        return original_reconcile(root)
    monkeypatch.setattr(owner, "_reconcile", interrupt)
    with pytest.raises(SystemExit):
        invoke(tmp_path)
    monkeypatch.setattr(owner, "_reconcile", original_reconcile)
    path = next(tmp_path.glob("*.exit.json"))
    value = json.loads(path.read_bytes())
    if damage == "partial":
        path.write_bytes(b"{")
    else:
        if damage == "wrong_request":
            value["owner"]["request_sha256"] = "b" * 64
        elif damage == "active_child":
            value["stopped"]["tree"]["active_processes"] = 1
        else:
            value["stopped"]["elapsed_seconds"] = True
        path.write_text(json.dumps(value))
    with pytest.raises(owner.PreviewOwnershipUnknown):
        invoke(tmp_path)
    assert (tmp_path / "active.json").exists()


def test_reopen_reconciles_only_complete_bound_stopped_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(owner, "run_owned_preview", lambda *a, **k: stopped())
    original_reconcile = owner._reconcile
    def interrupt(root):
        if (root / "active.json").exists():
            raise SystemExit("after durable stop")
        return original_reconcile(root)
    monkeypatch.setattr(owner, "_reconcile", interrupt)
    with pytest.raises(SystemExit):
        invoke(tmp_path)
    monkeypatch.setattr(owner, "_reconcile", original_reconcile)
    assert invoke(tmp_path) == stopped()
    assert len(list(tmp_path.glob("*.exit.json"))) == 2
    assert not (tmp_path / "active.json").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows actual cross-process file lock")
def test_other_process_cannot_claim_while_supervisor_holds_lock(tmp_path, monkeypatch):
    entered, finish = Event(), Event()
    def slow(*args, **kwargs):
        entered.set()
        assert finish.wait(25)
        return stopped()
    monkeypatch.setattr(owner, "run_owned_preview", slow)
    code = ("import sys; from dsnnml.service.cnn_control_preview_owner import "
            "run_persistent_control_preview, ControlPreviewBusy; "
            "\ntry: run_persistent_control_preview(sys.argv[1], ['not-launched'], request=b'request', timeout=5)"
            "\nexcept ControlPreviewBusy: sys.exit(7)"
            "\nelse: sys.exit(8)")
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(invoke, tmp_path)
        try:
            assert entered.wait(5)
            result = subprocess.run([sys.executable, "-B", "-c", code, str(tmp_path)],
                                    capture_output=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
            assert result.returncode == 7, result.stderr
        finally:
            finish.set()
        assert future.result() == stopped()


def test_partial_claim_is_preserved_after_write_failure(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("fsync failed")
    with monkeypatch.context() as patch:
        patch.setattr(owner.os, "fsync", fail)
        with pytest.raises(OSError, match="fsync failed"):
            invoke(tmp_path)
    monkeypatch.setattr(owner, "run_owned_preview", lambda *a, **k: pytest.fail("must not launch"))
    with pytest.raises(owner.PreviewOwnershipUnknown):
        invoke(tmp_path)


@pytest.mark.skipif(os.name != "nt", reason="Windows actual reopened supervisor process")
def test_unknown_exit_fences_fresh_process_not_just_python_state(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise owner.PreviewOwnershipUnknown("injected uncertain exit")
    monkeypatch.setattr(owner, "run_owned_preview", fail)
    with pytest.raises(owner.PreviewOwnershipUnknown):
        invoke(tmp_path)
    before = (tmp_path / "active.json").read_bytes()
    code = ("import sys; from dsnnml.service.cnn_control_preview_owner import "
            "run_persistent_control_preview, PreviewOwnershipUnknown; "
            "\ntry: run_persistent_control_preview(sys.argv[1], ['not-launched'], request=b'request', timeout=5)"
            "\nexcept PreviewOwnershipUnknown: sys.exit(7)"
            "\nelse: sys.exit(8)")
    result = subprocess.run([sys.executable, "-B", "-c", code, str(tmp_path)],
                            capture_output=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
    assert result.returncode == 7, result.stderr
    assert (tmp_path / "active.json").read_bytes() == before
