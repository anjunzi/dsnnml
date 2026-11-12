"""Strict receipt parser with synthetic observations; no process/training proof."""

import json

import pytest

from dsnnml.service import anomaly_preview_receipt as receipt


@pytest.fixture
def saved(tmp_path):
    reservation = dict(root_run_id="root", source_run_id="source", operation_id="operation",
                       prior_charged_seconds=1, reserved_seconds=5)
    stopped = dict(timed_out=False, elapsed_seconds=0.5,
        tree=dict(backend="windows_job_object", active_processes=0, total_processes=1,
                  child_pid=2, supervisor_pid=3, exitcode=0))
    path = receipt.persist_preview_exit(tmp_path, reservation, b"request", stopped)
    return tmp_path, reservation, path


@pytest.mark.parametrize("damage", ["empty", "truncated", "oversized", "deep", "duplicate", "extra",
    "elapsed_bool", "elapsed_nan", "elapsed_inf", "elapsed_negative", "prior_bool", "reserved_bool",
    "active_bool", "pid_bool", "timeout_number", "permission_number", "reservation_extra"])
def test_corrupt_receipt_rejected_without_rewrite(saved, damage):
    root, reservation, path = saved
    value = json.loads(path.read_bytes())
    if damage == "empty":
        raw = b""
    elif damage == "truncated":
        raw = path.read_bytes()[:-1]
    elif damage == "oversized":
        raw = b" " * 16385
    elif damage == "deep":
        raw = b"[" * 2000 + b"0" + b"]" * 2000
    elif damage == "duplicate":
        raw = b'{"schema_version":"1.0",' + path.read_bytes()[1:]
    else:
        if damage == "extra":
            value["unexpected"] = 0
        elif damage.startswith("elapsed_"):
            value["stopped"]["elapsed_seconds"] = {
                "elapsed_bool": True, "elapsed_nan": float("nan"),
                "elapsed_inf": float("inf"), "elapsed_negative": -1}[damage]
        elif damage == "prior_bool":
            value["reservation"]["prior_charged_seconds"] = True
        elif damage == "reserved_bool":
            value["reservation"]["reserved_seconds"] = True
        elif damage == "active_bool":
            value["stopped"]["tree"]["active_processes"] = False
        elif damage == "pid_bool":
            value["stopped"]["tree"]["child_pid"] = True
        elif damage == "timeout_number":
            value["stopped"]["timed_out"] = 0
        elif damage == "permission_number":
            value["recovery_authorized"] = 0
        else:
            value["reservation"]["unexpected"] = 0
        raw = json.dumps(value).encode()
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        receipt.inspect_preview_exit(root, reservation, b"request")
    assert path.read_bytes() == raw


def test_change_between_receipt_reads_is_rejected(saved, monkeypatch):
    root, reservation, path = saved
    original = receipt._read
    calls = []
    def read(*args):
        raw = original(*args)
        calls.append(True)
        if len(calls) == 1:
            value = json.loads(raw)
            value["stopped"]["elapsed_seconds"] += 1
            path.write_text(json.dumps(value))
        return raw
    monkeypatch.setattr(receipt, "_read", read)
    with pytest.raises(ValueError, match="changed during"):
        receipt.inspect_preview_exit(root, reservation, b"request")
    assert len(calls) == 2


def test_receipt_request_binding_is_exact(saved):
    root, reservation, _ = saved
    assert receipt.inspect_preview_exit(root, reservation, b"request")["recovery_authorized"] is False
    with pytest.raises(ValueError, match="binding"):
        receipt.inspect_preview_exit(root, reservation, b"different")
