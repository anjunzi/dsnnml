"""Maintainer commands are the test surface; no training or image building."""
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[2]


def command(*args):
    return subprocess.run([sys.executable, "-B", "-m", "scripts.maintainer_supervisor", *map(str, args)],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=20)


def test_initialize_creates_separate_trust_and_refuses_existing_runs(tmp_path):
    control, jobs = tmp_path / "control", tmp_path / "jobs"
    result = command("init", "--root", control, "--jobs", jobs)
    assert result.returncode == 0, result.stdout + result.stderr
    value = json.loads(result.stdout)
    assert value["state"] == "unregistered"
    assert value["recovery_authorized"] is False
    assert (control / "private/signing-key").is_file()
    assert not (control / "public/signing-key").exists()
    assert (jobs / ".maintainer-store.json").is_file()
    assert command("init", "--root", control, "--jobs", jobs).returncode == 1
    other = tmp_path / "historical-jobs"
    other.mkdir()
    (other / "control_plane.sqlite3").write_bytes(b"existing state must not be adopted")
    assert command("init", "--root", tmp_path / "another-control", "--jobs", other).returncode == 1
    assert not (other / ".maintainer-store.json").exists()


@pytest.mark.skipif(sys.platform != "linux", reason="live maintainer attestation uses Linux Unix sockets")
def test_host_status_requires_live_pinned_supervisor_and_never_grants_recovery(tmp_path):
    control, jobs = tmp_path / "c", tmp_path / "j"
    assert command("init", "--root", control, "--jobs", jobs).returncode == 0
    assert command("status", "--root", control).returncode == 1
    process = subprocess.Popen([sys.executable, "-B", "-m", "scripts.maintainer_supervisor", "daemon", "--root", str(control)],
                               cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        for _ in range(50):
            if (control / "public/supervisor.sock").exists() or process.poll() is not None:
                break
            time.sleep(0.1)
        assert process.poll() is None
        result = command("status", "--root", control)
        assert result.returncode == 0, result.stdout + result.stderr
        assert json.loads(result.stdout)["state"] == "unregistered"
        assert json.loads(result.stdout)["recovery_authorized"] is False
        (control / "public/verification-key").write_bytes(b"x" * 32)
        assert command("status", "--root", control).returncode == 1
    finally:
        process.terminate()
        process.wait(timeout=5)


def test_managed_store_cannot_be_opened_by_ordinary_service(tmp_path):
    from dsnnml.service.app import create_app
    control, jobs = tmp_path / "control", tmp_path / "jobs"
    assert command("init", "--root", control, "--jobs", jobs).returncode == 0
    with pytest.raises(ValueError, match="maintainer service entry"):
        create_app(jobs_dir=jobs)
    assert not (jobs / "control_plane.sqlite3").exists()
