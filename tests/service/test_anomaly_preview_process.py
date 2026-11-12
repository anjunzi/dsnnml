"""Real tiny Windows children, no dataset, model, or training."""

import hashlib
import json
import os
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.anomaly_preview_process import PreviewOwnershipUnknown, run_owned_preview
from dsnnml.service.anomaly_preview_receipt import persist_preview_exit

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows owned-tree supervision")


@pytest.mark.parametrize("exitcode", [0, 7])
def test_preview_observes_real_owned_exit(exitcode):
    code = f"import sys; assert sys.stdin.buffer.read() == b'preview'; sys.exit({exitcode})"
    result = run_owned_preview([sys.executable, "-c", code], request=b"preview", timeout=5)
    assert result["tree"]["exitcode"] == exitcode
    assert result["tree"]["backend"] == "windows_job_object"
    assert result["tree"]["active_processes"] == 0
    # Windows launchers/console support can add owned processes; the safety
    # invariant is an empty tree, not an exact implementation-specific count.
    assert result["tree"]["total_processes"] >= 1
    assert not result["timed_out"] and result["elapsed_seconds"] > 0


def test_preview_timeout_stops_owned_tree():
    code = "import sys,time; sys.stdin.buffer.read(); time.sleep(20)"
    result = run_owned_preview([sys.executable, "-c", code], request=b"preview", timeout=0.3)
    assert result["timed_out"]
    assert result["tree"]["exitcode"] != 0
    assert result["tree"]["active_processes"] == 0


def test_failed_assignment_never_releases_input(tmp_path, monkeypatch):
    from dsnnml.service import anomaly_preview_process as supervision
    marker = tmp_path / "must-not-run"
    code = f"import sys,pathlib; sys.stdin.buffer.read(); pathlib.Path({str(marker)!r}).touch()"
    monkeypatch.setattr(supervision, "create_windows_job", lambda process: (None, "injected"))
    with pytest.raises(PreviewOwnershipUnknown, match="injected"):
        run_owned_preview([sys.executable, "-c", code], request=b"preview", timeout=5)
    assert not marker.exists()


def test_preview_reaps_descendant_after_direct_child_success():
    code = ("import sys,subprocess; sys.stdin.buffer.read(); "
            "subprocess.Popen([sys.executable,'-c','import time; time.sleep(20)']); sys.exit(0)")
    result = run_owned_preview([sys.executable, "-c", code], request=b"preview", timeout=5)
    assert result["tree"]["exitcode"] == 0
    assert result["tree"]["total_processes"] >= 2
    assert result["tree"]["active_processes"] == 0


def test_real_preview_exit_receipt_is_exclusive_and_bound(tmp_path):
    request = b"preview"
    result = run_owned_preview([sys.executable, "-c", "import sys; sys.stdin.buffer.read()"],
                               request=request, timeout=5)
    reservation = dict(root_run_id="root", source_run_id="source", operation_id="operation",
                       prior_charged_seconds=1, reserved_seconds=5)
    path = persist_preview_exit(tmp_path, reservation, request, result)
    value = json.loads(path.read_text())
    assert value["reservation"] == reservation
    assert value["request_sha256"] == hashlib.sha256(request).hexdigest()
    assert value["stopped"] == result and value["recovery_authorized"] is False
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        persist_preview_exit(tmp_path, reservation, request, result)
    assert path.read_bytes() == before


@pytest.mark.parametrize("close_fails", [False, True])
def test_interruption_still_reaps_child_when_handle_close_fails(monkeypatch, close_fails):
    """Injected lifecycle test, not real OS process-stop evidence."""
    from dsnnml.service import anomaly_preview_process as supervision
    actions = []
    def interrupt(**kwargs):
        raise SystemExit("injected supervisor interruption")
    child = SimpleNamespace(pid=123, communicate=interrupt, poll=lambda: None,
        kill=lambda: actions.append("kill"), wait=lambda timeout: actions.append("wait"),
        stdin=SimpleNamespace(close=lambda: actions.append("stdin")))
    monkeypatch.setattr(supervision.subprocess, "Popen", lambda *a, **k: child)
    monkeypatch.setattr(supervision, "create_windows_job", lambda process: (456, ""))
    def close(handle):
        assert handle == 456
        actions.append("job")
        if close_fails:
            raise OSError("injected handle-close error")
    monkeypatch.setattr(supervision, "close_windows_job", close)
    with pytest.raises(OSError if close_fails else SystemExit):
        run_owned_preview(["test-only"], request=b"preview", timeout=5)
    assert actions == ["job", "kill", "wait", "stdin"]


def test_precanceled_preview_does_not_spawn(monkeypatch):
    from dsnnml.service import anomaly_preview_process as supervision

    token = CancellationToken()
    token.request("before launch")
    monkeypatch.setattr(supervision.subprocess, "Popen", lambda *a, **k: pytest.fail("must not spawn"))
    with pytest.raises(CancellationRequested, match="preview_before_spawn"):
        run_owned_preview(["not-launched"], request=b"preview", timeout=5, cancellation_token=token)


def test_timeout_covers_blocked_stdin_write():
    # More than pipe capacity; this child deliberately never reads stdin.
    result = run_owned_preview([sys.executable, "-c", "import time; time.sleep(20)"],
                               request=b"x" * (8 * 1024 * 1024), timeout=.3)
    assert result["timed_out"]
    assert result["tree"]["active_processes"] == 0
    assert result["elapsed_seconds"] < 5
    assert "canceled" not in result  # existing receipt shape remains unchanged


def test_cancel_during_blocked_stdin_stops_actual_tree(tmp_path):
    marker = tmp_path / "started"
    token = CancellationToken()
    code = (f"import pathlib,time; pathlib.Path({str(marker)!r}).touch(); time.sleep(20)")
    def cancel_when_started():
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        token.request("cancel blocked input")
    canceler = threading.Thread(target=cancel_when_started)
    canceler.start()
    try:
        result = run_owned_preview([sys.executable, "-c", code], request=b"x" * (8 * 1024 * 1024),
                                   timeout=8, cancellation_token=token)
    finally:
        canceler.join(timeout=6)
    assert marker.exists()
    assert result["canceled"] is True and result["timed_out"] is False
    assert result["tree"]["active_processes"] == 0
    assert result["elapsed_seconds"] < 5
    assert not any(t.name == "dsnnml-preview-io" and t.is_alive() for t in threading.enumerate())


def test_cancellation_request_after_child_exit_still_marks_receipt(monkeypatch):
    from dsnnml.service import anomaly_preview_process as supervision

    token = CancellationToken()
    observe = supervision.observe_owned_windows_job_exit
    def cancel_on_exit(*args, **kwargs):
        proof = observe(*args, **kwargs)
        if proof is not None:
            token.request("late cancellation")
        return proof
    monkeypatch.setattr(supervision, "observe_owned_windows_job_exit", cancel_on_exit)
    result = run_owned_preview([sys.executable, "-c", "import sys; sys.stdin.buffer.read()"],
                               request=b"preview", timeout=5, cancellation_token=token)
    assert result["tree"]["exitcode"] == 0
    assert result["canceled"] is True


def test_failed_cancel_termination_cannot_return_exit_receipt(monkeypatch):
    from dsnnml.service import anomaly_preview_process as supervision

    token = CancellationToken()
    monkeypatch.setattr(supervision, "terminate_windows_job_object", lambda handle: (False, "injected"))
    canceler = threading.Timer(.2, token.request)
    canceler.start()
    try:
        with pytest.raises(PreviewOwnershipUnknown, match="termination failed"):
            run_owned_preview([sys.executable, "-c", "import sys,time; sys.stdin.buffer.read(); time.sleep(20)"],
                              request=b"preview", timeout=5, cancellation_token=token)
    finally:
        canceler.join(timeout=1)
    assert not any(t.name == "dsnnml-preview-io" and t.is_alive() for t in threading.enumerate())
