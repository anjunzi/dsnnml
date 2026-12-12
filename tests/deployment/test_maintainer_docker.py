"""Opt-in real CLI + HTTP acceptance. Uses existing images; never builds/saves.

Runs only under Linux root with DSNNML_MAINTAINER_DOCKER_TEST=1 and a pinned
DSNNML_MAINTAINER_IMAGE. Container/network/task directories are fixture-owned.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.deployment.test_maintainer_supervisor import ROOT, command

pytestmark = pytest.mark.skipif(sys.platform != "linux" or os.environ.get("DSNNML_MAINTAINER_DOCKER_TEST") != "1",
                                reason="explicit isolated Docker acceptance required")


def docker(*args, check=True):
    result = subprocess.run(["docker", *map(str, args)], capture_output=True, text=True, timeout=30)
    if check:
        assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout.strip()


def http(container, method, path, body=None):
    code = ("import json,urllib.request,urllib.error; "
            "r=urllib.request.Request('http://127.0.0.1:8000'+" + repr(path) + ",method=" + repr(method)
            + ",headers={'Content-Type':'application/json'},data="
            + (repr(json.dumps(body).encode()) if body is not None else "None") + ");\n"
            "try:\n response=urllib.request.urlopen(r,timeout=15)\n"
            "except urllib.error.HTTPError as error:\n response=error\n"
            "print(json.dumps({'status':response.status,'body':json.loads(response.read())}))")
    return json.loads(docker("exec", container, "python", "-B", "-c", code))


def await_ready(container):
    for _ in range(40):
        try:
            if http(container, "GET", "/health")["status"] == 200:
                return
        except (AssertionError, ValueError):
            pass
        time.sleep(.25)
    pytest.fail(docker("logs", container))


@pytest.mark.parametrize("mode,window", [("thread", "epoch"), ("process", "delivery")])
def test_planned_stop_restart_existing_http_preserves_progress(tmp_path, mode, window):
    from tests.service.test_cnn_api import _dataset, _request
    image = os.environ["DSNNML_MAINTAINER_IMAGE"]
    device = os.environ.get("DSNNML_MAINTAINER_DEVICE", "cpu")
    assert device in {"cpu", "cuda:0"}
    assert image.startswith("sha256:") and os.geteuid() == 0
    control, jobs = tmp_path / "c", tmp_path / "j"
    init = command("init", "--root", control, "--jobs", jobs)
    assert init.returncode == 0, init.stdout + init.stderr
    pin = json.loads(init.stdout)["public_key_sha256"]
    _dataset(jobs / "data.npz")
    order = _request(Path("/jobs/data.npz"))
    order["device"] = device
    order["delivery_options"] = dict(onnx_simplify=False, fmu_readiness_check=False)
    (jobs / "gate-enabled").touch()
    source_tree = tmp_path / "source"
    source_tree.mkdir()
    for name in ("dsnnml", "scripts", "tests"):
        shutil.copytree(ROOT / name, source_tree / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    gpu_args = ["--gpus", "device=0"] if device == "cuda:0" else []
    container = docker("create", *gpu_args, "--network", "none", "--read-only", "--user", "10001:10001",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--restart", "no", "--ipc", "private",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=512m", "--mount", f"type=bind,src={jobs},dst=/jobs",
        "--mount", f"type=bind,src={control / 'public'},dst=/maintainer,readonly",
        "--mount", f"type=bind,src={source_tree},dst=/workspace,readonly", "--workdir", "/workspace",
        "-e", "PYTHONPATH=/workspace", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "OMP_NUM_THREADS=1",
        "-e", "MKL_NUM_THREADS=1", "-e", "GRPC_ENABLE_FORK_SUPPORT=0", "--entrypoint", "python", image,
        "-B", "-m", "tests.deployment.maintainer_fixture", pin, mode, window)
    with (tmp_path / "daemon.log").open("wb") as log:
        daemon = subprocess.Popen([sys.executable, "-B", "-m", "scripts.maintainer_supervisor", "daemon", "--root", str(control)],
                                  cwd=str(ROOT), stdout=log, stderr=log)
        try:
            enrolled = command("enroll", "--root", control, "--container", container)
            assert enrolled.returncode == 0, enrolled.stdout + enrolled.stderr
            started = command("start", "--root", control)
            assert started.returncode == 0, started.stdout + started.stderr + docker("logs", container)
            await_ready(container)
            accepted = http(container, "POST", "/production-orders", order)
            assert accepted["status"] == 202, accepted
            source = accepted["body"]["job_id"]
            for _ in range(120):
                if (jobs / "node.json").exists():
                    break
                time.sleep(.25)
            assert (jobs / "node.json").exists(), http(container, "GET", "/jobs/" + source)
            assert command("start", "--root", control).returncode == 1  # Old instance is still live.
            assert command("stop", "--root", control).returncode == 1  # No implicit destructive mode.
            stopped = command("stop", "--root", control, "--checkpoint-stop")
            assert stopped.returncode == 0, stopped.stdout + stopped.stderr
            if window == "epoch":
                (jobs / "gate-enabled").unlink()
            before = {str(p.relative_to(jobs)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in (jobs / source).rglob("*") if p.is_file() and p.suffix in {".pt", ".onnx", ".npz"}}
            from dsnnml.service.sensitivity_owner_lock import AnalysisOwnerLock
            ownership = AnalysisOwnerLock(jobs / ".maintainer-owner.lock")
            try:
                assert command("start", "--root", control).returncode == 1
            finally:
                ownership.close()
            restarted = command("start", "--root", control)
            assert restarted.returncode == 0, restarted.stdout + restarted.stderr + docker("logs", container)
            await_ready(container)
            from dsnnml.service.order_repository import ReadOnlyRunRepository
            from tests.service.test_restart_stop_fence_api import _storage_fault
            from dsnnml.service.maintainer_protocol import read, request
            saved = ReadOnlyRunRepository(jobs / "control_plane.sqlite3").get_run_with_order(source)["run"]
            assert saved["status"] == "failed", saved
            original_jobs = http(container, "GET", "/jobs")
            _storage_fault(jobs, source, lambda value: value["ordinary_launch_authority"].update(nonce="0" * 32))
            denied = http(container, "POST", f"/jobs/{source}/retry", {})
            assert denied["status"] == 409 and denied["body"]["error"]["code"] == "RECOVERY_STOP_UNVERIFIED", denied
            _storage_fault(jobs, source, lambda value: (value.clear(), value.update(saved)))
            # Old-session replay and unrelated scope cannot solicit a current receipt.
            old = saved["maintainer_launch"]["bootstrap"]
            assert "error" in request(control / "public", pin, "attest", launch=old, source=source)
            bootstrap = read(jobs / ".maintainer-start.json")
            bootstrap["store_id"] = "wrong-store"
            assert "error" in request(control / "public", pin, "attest", launch=bootstrap, source=source)
            alias = tmp_path / "task-alias"
            alias.symlink_to(jobs, target_is_directory=True)
            for mounted in (jobs, alias):
                contender = docker("run", "-d", "--network", "none", "--mount", f"type=bind,src={mounted},dst=/jobs",
                                   "--entrypoint", "python", image, "-c", "import time; time.sleep(30)")
                try:
                    denied = http(container, "POST", f"/jobs/{source}/retry", {})
                    assert denied["status"] == 409 and denied["body"]["error"]["code"] == "RECOVERY_STOP_UNVERIFIED", denied
                finally:
                    docker("stop", "--time", "1", contender)
                    docker("rm", contender)
            assert http(container, "GET", "/jobs") == original_jobs
            if window == "delivery":
                # A second planned stop during delivery produces a real third
                # generation; ancestors stay byte-identical and never retrain.
                middle = http(container, "POST", f"/jobs/{source}/retry", dict(idempotency_key="middle-delivery"))
                assert middle["status"] == 202, middle
                source = middle["body"]["job_id"]
                for _ in range(120):
                    if json.loads((jobs / "node.json").read_text())["run_id"] == source:
                        break
                    time.sleep(.25)
                assert json.loads((jobs / "node.json").read_text())["run_id"] == source
                assert command("stop", "--root", control, "--checkpoint-stop").returncode == 0
                (jobs / "gate-enabled").unlink()
                before.update({str(p.relative_to(jobs)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (jobs / source).rglob("*") if p.is_file() and p.suffix in {".pt", ".onnx", ".npz"}})
                started = command("start", "--root", control)
                assert started.returncode == 0, started.stdout + started.stderr
                await_ready(container)
            accepted = http(container, "POST", f"/jobs/{source}/retry", dict(idempotency_key="planned-retry"))
            assert accepted["status"] == 202, accepted
            target = accepted["body"]["job_id"]
            for _ in range(120):
                result = http(container, "GET", "/jobs/" + target)["body"]
                if result["status"] in {"succeeded", "failed", "canceled"}:
                    break
                time.sleep(.25)
            assert result["status"] == "succeeded", result
            assert result["device"] == device
            assert result["summary"]["resumed_from_epoch"] == (1 if window == "epoch" else 2)
            events = http(container, "GET", f"/jobs/{target}/events")["body"]
            assert [event["epoch"] for event in events if event["event"] == "epoch"] == ([2] if window == "epoch" else [])
            assert before and all(hashlib.sha256((jobs / p).read_bytes()).hexdigest() == h for p, h in before.items())
            assert command("revoke", "--root", control).returncode == 0
            refused = http(container, "POST", f"/jobs/{source}/retry", dict(idempotency_key="after-revoke"))
            assert refused["status"] == 409, refused
            assert refused["body"]["error"]["code"] == "RECOVERY_STOP_UNVERIFIED", refused
        finally:
            # Only this fixture's exact container; retain logs and all task data.
            docker("stop", "--time", "2", container, check=False)
            (tmp_path / "container.log").write_text(docker("logs", container, check=False))
            docker("rm", container, check=False)
            daemon.terminate()
            daemon.wait(timeout=5)
