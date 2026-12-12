"""SAFE-01b: actual semantics and owned detached three-level descendants."""

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest

from tests.service.semantic_process_boundary import chain_command, replace_launch, worker_command
from tests.service.test_cnn_temporal_linux_supervision_api import _host_policy, _live
from tests.service.test_cnn_temporal_semantics_source_authority_api import live_chain as live_chain
from tests.service.test_cnn_temporal_source import files

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux owned semantic supervision")


def test_semantic_success_requires_all_three_detached_levels_stopped(live_chain, tmp_path, monkeypatch):
    client, root, source, data = live_chain
    endpoint = f"/jobs/{root.name}/cnn-temporal-semantics/validate"
    baseline = client.post(endpoint)
    assert baseline.status_code == 200 and baseline.json()["status"] == "semantics_verified"
    before = files(root), files(source), files(data), client.get("/jobs").json()
    policy, environment = _host_policy(), dict(os.environ)
    sentinel = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", "import time;time.sleep(60)"])
    calls = []

    def replacement(command):
        calls.append(True)
        return chain_command(command, tmp_path)

    try:
        with monkeypatch.context() as boundary:
            replace_launch(boundary, replacement)
            response = client.post(endpoint)
        assert calls == [True]
        assert response.status_code == 200 and response.json() == baseline.json(), response.text
        pids = [int((tmp_path / (str(level) + ".pid")).read_text()) for level in range(1, 4)]
        assert all(not _live(pid) for pid in pids), "HTTP approved while detached descendant chain remained live"
        assert sentinel.poll() is None
    finally:
        (tmp_path / "release").touch()
        sentinel.terminate()
        sentinel.wait(timeout=5)
        deadline = time.monotonic() + 5
        while any(_live(int(p.read_text())) for p in tmp_path.glob("*.pid")) and time.monotonic() < deadline:
            time.sleep(.01)
        assert all(not _live(int(p.read_text())) for p in tmp_path.glob("*.pid"))
    assert (files(root), files(source), files(data), client.get("/jobs").json()) == before
    assert _host_policy() == policy and dict(os.environ) == environment


def _await(predicate, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(.02)
    return bool(predicate())


def test_service_main_exit_stops_semantic_chain_without_reusable_proof(live_chain, tmp_path):
    client, root, source, data = live_chain
    endpoint = f"/jobs/{root.name}/cnn-temporal-semantics/validate"
    baseline = client.post(endpoint)
    assert baseline.status_code == 200 and baseline.json()["status"] == "semantics_verified"
    before = files(root), files(source), files(data), client.get("/jobs").json()
    temp = tmp_path / "temp"
    temp.mkdir()
    helper = Path(__file__).with_name("semantic_linux_host.py")
    guardian = None
    with (tmp_path / "host.log").open("wb") as log, ThreadPoolExecutor(max_workers=1) as executor:
        host = subprocess.Popen([sys.executable, "-I", "-B", str(helper), str(tmp_path), str(root.parent)],
                                env={**os.environ, "TMPDIR": str(temp)}, stdout=log, stderr=log)
        try:
            assert _await(lambda: (tmp_path / "ready.json").exists() or host.poll() is not None, 30)
            assert host.poll() is None, (tmp_path / "host.log").read_text()
            port = json.loads((tmp_path / "ready.json").read_text())["port"]

            def post():
                with httpx.Client(timeout=55, trust_env=False) as network:
                    return network.post(f"http://127.0.0.1:{port}" + endpoint)

            request = executor.submit(post)
            assert _await(lambda: (tmp_path / "3.pid").exists() or request.done(), 30)
            assert not request.done(), "host must exit during an actual unfinished HTTP observation"
            guardian = json.loads((tmp_path / "guardian.json").read_text())
            pids = [int(p.read_text()) for p in tmp_path.glob("*.pid")]
            assert len(pids) == 4 and all(_live(pid) for pid in pids)
            assert _live(guardian["pid"]) and Path(guardian["report"]).is_file()
            host.kill()  # Exact owned Popen handle, never an arbitrary PID.
            assert host.wait(timeout=5) == -9
            assert _await(lambda: all(not _live(pid) for pid in pids + [guardian["pid"]]), 5)
            with pytest.raises(httpx.TransportError):
                request.result(timeout=5)
            assert not Path(guardian["proof"]).exists(), "owner loss must not mint an approval proof"
            assert Path(guardian["report"]).is_file(), "partial result retained, not promoted to approval"
        finally:
            (tmp_path / "release").touch()
            if host.poll() is None:
                host.kill()
                host.wait(timeout=5)
            assert _await(lambda: all(not _live(int(p.read_text())) for p in tmp_path.glob("*.pid")), 5)
    assert (files(root), files(source), files(data), client.get("/jobs").json()) == before
    # A fresh service instance re-observes authority and computes a new report;
    # the abandoned report/nonce is never offered as a recovery receipt.
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    with TestClient(create_app(jobs_dir=root.parent)) as restarted:
        assert restarted.post(endpoint).json() == baseline.json()
        assert restarted.get("/jobs").json() == before[-1]
    assert (files(root), files(source), files(data)) == before[:3]


@pytest.mark.parametrize("failure", ["deny_prctl", "missing_proof", "wrong_nonce", "nonempty_tree"])
def test_semantics_refuses_unknown_stop_even_with_valid_partial_report(live_chain, monkeypatch, failure):
    client, root, source, data = live_chain
    endpoint = f"/jobs/{root.name}/cnn-temporal-semantics/validate"
    before = files(root), files(source), files(data), client.get("/jobs").json()
    original = subprocess.Popen
    injected = []

    def launch(args, **kwargs):
        command, spec = worker_command(args)
        if command is not None:
            assert spec is not None
            code = "import ctypes,json,pathlib,runpy,sys\nsys.argv=sys.argv[1:]\n"
            if failure == "deny_prctl":
                code += "class Denied:\n def prctl(self,*args): return -1\nctypes.CDLL=lambda *a,**k: Denied()\n"
            code += ("try: runpy.run_path(sys.argv[0],run_name='__main__')\n"
                     "except SystemExit as e:\n if e.code != 0: raise\n"
                     "p=pathlib.Path(sys.argv[2])\n")
            if failure == "missing_proof":
                code += "p.unlink()\n"
            elif failure == "wrong_nonce":
                code += "v=json.loads(p.read_text());v['nonce']='wrong';p.write_text(json.dumps(v))\n"
            elif failure == "nonempty_tree":
                code += "v=json.loads(p.read_text());v['tree']['active_processes']=1;p.write_text(json.dumps(v))\n"
            args = [args[0], "-I", "-S", "-B", "-c", code] + args[4:]
            injected.append(True)
        return original(args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(subprocess, "Popen", launch)
        response = client.post(endpoint)
    assert injected == [True] and response.status_code == 200
    report = response.json()
    assert report["status"] == "incomplete" and report["issues"][0]["code"] == "SEMANTICS_FAILED"
    assert report["checks"] == [] and not report["training_performed"] and not report["cleanup_allowed"]
    assert client.post(endpoint).json()["status"] == "semantics_verified"
    assert (files(root), files(source), files(data), client.get("/jobs").json()) == before


def test_semantic_real_deadline_stops_three_levels_and_releases_slot(live_chain, tmp_path, monkeypatch):
    client, root, source, data = live_chain
    endpoint = f"/jobs/{root.name}/cnn-temporal-semantics/validate"
    before = files(root), files(source), files(data), client.get("/jobs").json()
    try:
        with monkeypatch.context() as boundary:
            replace_launch(boundary, lambda command: chain_command(command, tmp_path, hold=True))
            started = time.monotonic()
            response = client.post(endpoint)
            elapsed = time.monotonic() - started
        assert 45 <= elapsed < 49, elapsed
        assert response.status_code == 200
        report = response.json()
        assert report["status"] == "incomplete" and report["issues"][0]["code"] == "SEMANTICS_TIMEOUT"
        pids = list(tmp_path.glob("*.pid"))
        assert len(pids) == 4 and all(not _live(int(p.read_text())) for p in pids)
    finally:
        (tmp_path / "release").touch()
        assert _await(lambda: all(not _live(int(p.read_text())) for p in tmp_path.glob("*.pid")), 5)
    assert client.post(endpoint).json()["status"] == "semantics_verified"
    assert (files(root), files(source), files(data), client.get("/jobs").json()) == before
