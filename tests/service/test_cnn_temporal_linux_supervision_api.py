"""Linux source/graph HTTP supervision; owned tiny fixtures, not host fault proof."""

import ctypes
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_cnn_temporal_source_supervision_api import preview_request

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux owned preview supervision")


def _live(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except FileNotFoundError:
        return False


def _host_policy():
    value = ctypes.c_int()
    assert ctypes.CDLL(None).prctl(37, ctypes.byref(value), 0, 0, 0) == 0
    return value.value, signal.getsignal(signal.SIGCHLD)


def _replace_preview_launch(monkeypatch, replacement):
    """Fault injection at the OS launch boundary, never fake HTTP validation."""
    original = subprocess.Popen

    def launch(args, **kwargs):
        if "dsnnml.service.cnn_temporal_source_validation" in args:
            args = replacement(list(args))
        elif any(str(arg).endswith("_linux_preview_guardian.py") for arg in args):
            # The private supervisor receives a bounded, service-created spec.
            # Substitute only its worker command, not the guardian or its proof.
            spec_path = Path(args[-2])
            spec = json.loads(spec_path.read_text())
            spec["command"] = replacement(spec["command"])
            spec_path.write_text(json.dumps(spec))
        return original(args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", launch)


@pytest.mark.parametrize("kind", ["source", "graph"])
def test_success_waits_for_detached_descendant_and_preserves_unrelated_process(
        trained_source, tmp_path, monkeypatch, kind):
    marker, release = tmp_path / "child.pid", tmp_path / "release"
    descendant = ("import os,pathlib,time\n"
                  f"pathlib.Path({str(marker)!r}).write_text(str(os.getpid()))\n"
                  "deadline=time.monotonic()+60\n"
                  f"while not pathlib.Path({str(release)!r}).exists() and time.monotonic()<deadline: time.sleep(.01)\n")
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        endpoint, request = preview_request(client, trained_source, tmp_path, kind)
        baseline = client.post(endpoint, json=request)
        assert baseline.status_code == 200 and baseline.json()["valid"], baseline.text
        before = files(trained_source), files(tmp_path / "temporal"), client.get("/jobs").json()
        environment = dict(os.environ)
        host_policy = _host_policy()
        sentinel = subprocess.Popen([sys.executable, "-B", "-c", "import time;time.sleep(60)"])
        calls = []

        def substitute(args):
            output = args[-1]
            code = ("import pathlib,subprocess,sys,time\n"
                    "sys.stdin.buffer.read()\n"
                    f"child=subprocess.Popen([sys.executable,'-B','-c',{descendant!r}],start_new_session=True)\n"
                    "deadline=time.monotonic()+10\n"
                    f"while not pathlib.Path({str(marker)!r}).exists() and time.monotonic()<deadline: time.sleep(.01)\n"
                    f"pathlib.Path({output!r}).write_text({baseline.text!r})\n")
            calls.append(True)
            return [args[0], "-B", "-c", code]

        try:
            with monkeypatch.context() as fault:
                _replace_preview_launch(fault, substitute)
                response = client.post(endpoint, json=request)
            assert response.status_code == 200 and response.json() == baseline.json()
            assert calls and marker.is_file()
            assert not _live(int(marker.read_text())), "HTTP accepted success while detached descendant still ran"
            assert sentinel.poll() is None, "unrelated process was terminated"
        finally:
            release.write_text("stop owned fixture")
            sentinel.terminate()
            sentinel.wait(timeout=5)
            if marker.is_file():
                deadline = time.monotonic() + 5
                while _live(int(marker.read_text())) and time.monotonic() < deadline:
                    time.sleep(.01)
                assert not _live(int(marker.read_text()))
        assert (files(trained_source), files(tmp_path / "temporal"), client.get("/jobs").json()) == before
        assert dict(os.environ) == environment
        assert _host_policy() == host_policy


@pytest.mark.parametrize("kind", ["source", "graph"])
@pytest.mark.parametrize("failure", ["deny_prctl", "missing_proof", "wrong_request", "nonempty_tree", "not_started_success"])
def test_unknown_linux_ownership_never_returns_approval(trained_source, tmp_path, monkeypatch, kind, failure):
    original = subprocess.Popen
    calls = []

    def fault_at_process_boundary(args, **kwargs):
        if any(str(arg).endswith("_linux_preview_guardian.py") for arg in args):
            code = "import ctypes,json,pathlib,runpy,sys\nsys.argv=sys.argv[1:]\n"
            if failure == "deny_prctl":
                code += ("class Denied:\n"
                         " def prctl(self,*args): return -1\n"
                         "ctypes.CDLL=lambda *a,**kw: Denied()\n")
            code += ("try: runpy.run_path(sys.argv[0],run_name='__main__')\n"
                     "except SystemExit as e:\n"
                     " if e.code != 0: raise\n"
                     "p=pathlib.Path(sys.argv[2])\n")
            if failure == "missing_proof":
                code += "p.unlink()\n"  # Only this fixture's private proof.
            elif failure == "wrong_request":
                code += "value=json.loads(p.read_text()); value['request_sha256']='0'*64; p.write_text(json.dumps(value))\n"
            elif failure == "nonempty_tree":
                code += "value=json.loads(p.read_text()); value['tree']['active_processes']=1; p.write_text(json.dumps(value))\n"
            elif failure == "not_started_success":
                code += ("value=json.loads(p.read_text()); value['tree'].update(child_pid=None,exitcode=None,reaped_processes=0); "
                         "value['timed_out']=False; p.write_text(json.dumps(value))\n")
            args = [args[0], "-I", "-S", "-B", "-c", code] + args[4:]
            calls.append(True)
        return original(args, **kwargs)

    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        endpoint, request = preview_request(client, trained_source, tmp_path, kind)
        baseline = client.post(endpoint, json=request)
        assert baseline.status_code == 200 and baseline.json()["valid"]
        before = files(trained_source), files(tmp_path / "temporal"), client.get("/jobs").json()
        with monkeypatch.context() as fault:
            fault.setattr(subprocess, "Popen", fault_at_process_boundary)
            response = client.post(endpoint, json=request)
        assert calls and response.status_code == 200
        assert not response.json()["valid"] and response.json()["report"] is None
        assert response.json()["error_items"][0]["code"] == "CNN_TEMPORAL_SOURCE_FAILED"
        assert str(trained_source) not in response.text
        assert client.post(endpoint, json=request).json() == baseline.json(), "preview slot was not released"
        assert (files(trained_source), files(tmp_path / "temporal"), client.get("/jobs").json()) == before


@pytest.mark.parametrize("kind", ["source", "graph"])
def test_linux_pipe_deadline_reaps_detached_child_without_extending_timeout(trained_source, tmp_path, monkeypatch, kind):
    marker, release = tmp_path / "stalled-child.pid", tmp_path / "release"
    descendant = ("import os,pathlib,time\n"
                  f"pathlib.Path({str(marker)!r}).write_text(str(os.getpid()))\n"
                  "deadline=time.monotonic()+60\n"
                  f"while not pathlib.Path({str(release)!r}).exists() and time.monotonic()<deadline: time.sleep(.01)\n")
    calls = []

    def stalled_reader(args):
        calls.append(True)
        code = ("import subprocess,sys,time\n"
                f"subprocess.Popen([sys.executable,'-B','-c',{descendant!r}],start_new_session=True)\n"
                "time.sleep(55)\n")
        return [args[0], "-B", "-c", code]

    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        endpoint, request = preview_request(client, trained_source, tmp_path, kind)
        request["artifact"].setdefault("metadata", {})["transport_probe"] = "x" * 200_000
        baseline = client.post(endpoint, json=request)
        assert baseline.status_code == 200 and baseline.json()["valid"]
        before = files(trained_source), files(tmp_path / "temporal"), client.get("/jobs").json()
        environment = dict(os.environ)
        try:
            with monkeypatch.context() as fault:
                _replace_preview_launch(fault, stalled_reader)
                started = time.monotonic()
                response = client.post(endpoint, json=request)
                elapsed = time.monotonic() - started
            assert calls and marker.is_file()
            assert response.status_code == 200 and not response.json()["valid"]
            assert response.json()["report"] is None
            assert response.json()["error_items"][0]["code"] == "CNN_TEMPORAL_SOURCE_TIMEOUT"
            assert 44 <= elapsed < 49, elapsed
            assert not _live(int(marker.read_text())), "timed-out preview left a detached child"
        finally:
            release.write_text("stop owned fixture")
            if marker.is_file():
                deadline = time.monotonic() + 5
                while _live(int(marker.read_text())) and time.monotonic() < deadline:
                    time.sleep(.01)
                assert not _live(int(marker.read_text()))
        assert client.post(endpoint, json=request).json() == baseline.json()
        assert (files(trained_source), files(tmp_path / "temporal"), client.get("/jobs").json()) == before
        assert dict(os.environ) == environment


@pytest.mark.parametrize("kind", ["source", "graph"])
def test_guardian_cannot_claim_itself_as_the_preview_child(trained_source, tmp_path, monkeypatch, kind):
    original = subprocess.Popen
    calls = []

    def invalid_proof(args, **kwargs):
        if any(str(arg).endswith("_linux_preview_guardian.py") for arg in args):
            code = ("import json,os,pathlib,runpy,sys\n"
                    "sys.argv=sys.argv[1:]\n"
                    "try: runpy.run_path(sys.argv[0],run_name='__main__')\n"
                    "except SystemExit as e:\n"
                    " if e.code != 0: raise\n"
                    "p=pathlib.Path(sys.argv[2]); value=json.loads(p.read_text())\n"
                    "value['tree']['child_pid']=os.getpid()\n"
                    "p.write_text(json.dumps(value))\n")
            args = [args[0], "-I", "-S", "-B", "-c", code] + args[4:]
            calls.append(True)
        return original(args, **kwargs)

    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        endpoint, request = preview_request(client, trained_source, tmp_path, kind)
        before = files(trained_source), files(tmp_path / "temporal"), client.get("/jobs").json()
        with monkeypatch.context() as fault:
            fault.setattr(subprocess, "Popen", invalid_proof)
            response = client.post(endpoint, json=request)
        assert calls and response.status_code == 200
        assert not response.json()["valid"] and response.json()["report"] is None
        assert response.json()["error_items"][0]["code"] == "CNN_TEMPORAL_SOURCE_FAILED"
        assert str(trained_source) not in response.text
        assert (files(trained_source), files(tmp_path / "temporal"), client.get("/jobs").json()) == before
