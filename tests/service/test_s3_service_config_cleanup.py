"""Drive the real service-entry test's cleanup through an OS-process double.

No service is launched and no recovery authority is created by these tests.
Storage setup is a substitute; this only qualifies the test cleanup path.
"""

import io
import subprocess
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from tests.service import test_s3_service_config as entry


@pytest.mark.parametrize("mode", ["normal", "ignores-terminate", "kill-timeout"])
def test_idle_service_cleanup_is_bounded_even_when_stop_times_out(tmp_path, monkeypatch, mode):
    class OwnedProcess:
        def __init__(self):
            self.returncode = None
            self.stdout, self.stderr = io.StringIO(), io.StringIO()
            self.events = []

        def __enter__(self):
            return self

        def __exit__(self, *_):
            # Popen.__exit__ calls wait() without a timeout. Detect the unsafe
            # path deterministically instead of hanging a real test process.
            self.events.append(("implicit-wait", None))
            assert self.returncode is not None, "context exit would wait without a bound"

        def poll(self):
            return self.returncode

        def terminate(self):
            self.events.append(("terminate", None))
            if mode == "normal":
                self.returncode = 0

        def kill(self):
            self.events.append(("kill", None))
            if mode != "kill-timeout":
                self.returncode = -9

        def communicate(self, timeout=None):
            self.events.append(("communicate", timeout))
            assert timeout is not None and 0 < timeout <= 15
            if self.returncode is None:
                raise subprocess.TimeoutExpired("owned-synthetic-service", timeout)
            return "", ""

    class IdleClient:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def get(self, url):
            assert url.startswith("http://127.0.0.1:")
            return SimpleNamespace(status_code=200, json=lambda: {"orders": []})

    owned = OwnedProcess()
    monkeypatch.setattr(entry, "s3_https_fixture", lambda root: nullcontext(SimpleNamespace(seed=lambda *a: None)))
    monkeypatch.setattr(entry, "config_file", lambda *a: (tmp_path / "unused.json", "0" * 64))
    monkeypatch.setattr(entry, "load_s3_config", lambda *a, **k: SimpleNamespace(open_inputs=lambda **kw: nullcontext()))
    monkeypatch.setattr(entry, "subprocess", SimpleNamespace(
        Popen=lambda *a, **k: owned,
        run=lambda *a, **k: SimpleNamespace(returncode=2),
        PIPE=subprocess.PIPE, TimeoutExpired=subprocess.TimeoutExpired,
    ))
    monkeypatch.setattr(entry.httpx, "Client", lambda *a, **k: IdleClient())
    if mode == "kill-timeout":
        with pytest.raises(subprocess.TimeoutExpired):
            entry.test_existing_server_entry_starts_only_with_verified_prepared_inputs(tmp_path)
    else:
        entry.test_existing_server_entry_starts_only_with_verified_prepared_inputs(tmp_path)
    assert ("implicit-wait", None) not in owned.events
    assert owned.stdout.closed and owned.stderr.closed
    assert sum(name == "kill" for name, _ in owned.events) == (mode != "normal")
    assert [limit for name, limit in owned.events if name == "communicate"] == (
        [15] if mode == "normal" else [15, 5]
    )
