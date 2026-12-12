"""Exercise real test fixtures' cleanup with doubles, never mint stop evidence."""

import multiprocessing
import subprocess
from types import SimpleNamespace

import pytest

from tests.service import test_s3_preparation_retry as retry
from tests.service import test_s3_preparation_settlement as settlement
from tests.service import test_s3_publication_process_http as process_http


@pytest.mark.parametrize("entry", ["retry", "settlement"])
@pytest.mark.parametrize("mode", ["normal", "ignores-terminate", "kill-timeout"])
def test_preparer_exit_cleanup_is_bounded(tmp_path, monkeypatch, entry, mode):
    class OwnedProcess:
        exitcode = None

        def __init__(self):
            self.events = []

        def start(self):
            pass

        def join(self, timeout=None):
            assert timeout in (20, 5)
            self.events.append(("join", timeout))

        def is_alive(self):
            return self.exitcode is None

        def terminate(self):
            self.events.append("terminate")
            if mode == "normal":
                self.exitcode = -15

        def kill(self):
            self.events.append("kill")
            if mode != "kill-timeout":
                self.exitcode = -9

        def close(self):
            if self.is_alive():
                raise ValueError("cannot close a live process")
            self.events.append("close")

    owned = OwnedProcess()
    monkeypatch.setattr(multiprocessing, "get_context", lambda _: SimpleNamespace(Process=lambda **kw: owned))
    with pytest.raises(AssertionError):
        if entry == "retry":
            retry.failed_prepared_source(tmp_path, owner_exit=True)
        else:
            settlement.test_actual_preparer_exit_is_observed_before_failure_closure(tmp_path, False)
    assert owned.events.count("kill") == (mode != "normal")
    assert ("close" in owned.events) == (mode != "kill-timeout")
    assert [event for event in owned.events if isinstance(event, tuple)] == (
        [("join", 20), ("join", 5)] if mode == "normal" else [("join", 20), ("join", 5), ("join", 5)]
    )


@pytest.mark.parametrize("mode", ["normal", "ignores-terminate", "kill-timeout"])
def test_owned_http_service_cleanup_has_no_implicit_wait(tmp_path, monkeypatch, mode):
    class OwnedProcess:
        returncode = None

        def __init__(self):
            self.events = []

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.events.append("implicit-wait")
            assert self.returncode is not None, "Popen context would wait without a bound"

        def poll(self):
            return self.returncode

        def terminate(self):
            if mode == "normal":
                self.returncode = 0

        def kill(self):
            self.events.append("kill")
            if mode != "kill-timeout":
                self.returncode = -9

        def wait(self, timeout=None):
            assert timeout in (15, 10)
            self.events.append(("wait", timeout))
            if self.returncode is None:
                raise subprocess.TimeoutExpired("owned-synthetic-cli", timeout)
            return self.returncode

    class PortReservation:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def bind(self, address):
            assert address == ("127.0.0.1", 0)

        def getsockname(self):
            return ("127.0.0.1", 12345)

    class HealthyClient:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def get(self, path):
            assert path == "/health"
            return SimpleNamespace(status_code=200)

    owned = OwnedProcess()
    logs = []

    def start(*args, **kwargs):
        logs.append(kwargs["stdout"])
        return owned

    monkeypatch.setattr(process_http.subprocess, "Popen", start)
    monkeypatch.setattr(process_http.socket, "socket", PortReservation)
    monkeypatch.setattr(process_http.httpx, "Client", lambda **kw: HealthyClient())

    def run_fixture():
        with process_http.owned_service(tmp_path, tmp_path / "unused.json", "0" * 64, name="fake-owned"):
            pass

    if mode == "kill-timeout":
        with pytest.raises(subprocess.TimeoutExpired):
            run_fixture()
    else:
        run_fixture()
    assert "implicit-wait" not in owned.events
    assert owned.events.count("kill") == (mode != "normal")
    assert [event for event in owned.events if isinstance(event, tuple)] == (
        [("wait", 15)] if mode == "normal" else [("wait", 15), ("wait", 10)]
    )
    assert logs and all(log.closed for log in logs)
