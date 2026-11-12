"""Public source/graph checks must bound IO and prove owned preview shutdown."""

import ctypes
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_temporal_graph import recipe
from tests.service.test_cnn_temporal_source import body, files
from tests.service.test_cnn_temporal_source import trained_source as trained_source

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows preview pipe and owned-tree supervision")


def preview_request(client, source, tmp_path, kind):
    request = body(tmp_path)
    if kind == "graph":
        preview = client.post(f"/jobs/{source.name}/cnn-temporal-source/validate", json=request)
        assert preview.status_code == 200 and preview.json()["valid"], preview.text
        request = {"artifact": request["artifact"], "recipe_snapshot": recipe(
            source.name, preview.json()["report"]["source"]["source_identity"], request["parameters"])}
    return f"/jobs/{source.name}/cnn-temporal-{kind}/validate", request


@pytest.mark.parametrize("kind", ["source", "graph"])
def test_preview_pipe_write_is_deadline_bounded(trained_source, tmp_path, monkeypatch, kind):
    # Valid ArtifactRef metadata keeps the HTTP body below its 1 MiB limit
    # while exceeding an anonymous pipe buffer.
    module = "dsnnml.service.cnn_temporal_source_validation"
    original = subprocess.Popen
    children = []

    def stalled_reader(args, **kwargs):
        if module in args:
            # External process boundary: no stdin consumption. Finite lifetime
            # bounds the OLD broken implementation too; no orphan on test failure.
            child = original([args[0], "-B", "-c", "import time; time.sleep(52)"], **kwargs)
            children.append(child)
            return child
        return original(args, **kwargs)

    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        endpoint, request = preview_request(client, trained_source, tmp_path, kind)
        request["artifact"].setdefault("metadata", {})["transport_probe"] = "x" * 200_000
        baseline = client.post(endpoint, json=request)
        assert baseline.status_code == 200 and baseline.json()["valid"], baseline.text
        before = files(trained_source), files(tmp_path / "temporal"), client.get("/jobs").json()
        environment = dict(os.environ)
        try:
            with monkeypatch.context() as fault:
                fault.setattr(subprocess, "Popen", stalled_reader)
                started = time.monotonic()
                response = client.post(endpoint, json=request)
                elapsed = time.monotonic() - started
            assert response.status_code == 200, response.text
            assert not response.json()["valid"] and response.json()["report"] is None
            assert response.json()["error_items"][0]["code"] == "CNN_TEMPORAL_SOURCE_TIMEOUT"
            assert elapsed < 49, f"45-second preview deadline did not bound stdin IO: {elapsed:.3f}s"
            assert children and all(child.poll() is not None for child in children)
            assert str(trained_source) not in response.text
        finally:
            for child in children:
                if child.poll() is None:
                    child.kill()
                child.wait(timeout=5)
        assert client.post(endpoint, json=request).json() == baseline.json()
        assert (files(trained_source), files(tmp_path / "temporal"), client.get("/jobs").json()) == before
        assert dict(os.environ) == environment


@pytest.mark.parametrize("kind", ["source", "graph"])
@pytest.mark.parametrize("stop", ["completion", "timeout"])
def test_preview_reaps_owned_descendant(trained_source, tmp_path, monkeypatch, kind, stop):
    import _winapi

    module = "dsnnml.service.cnn_temporal_source_validation"
    marker, release = tmp_path / "descendant.pid", tmp_path / "observer-ready"
    original = subprocess.Popen
    children, reports = [], []
    descendant = ("import os,pathlib,time; "
                  f"pathlib.Path({str(marker)!r}).write_text(str(os.getpid())); time.sleep(90)")

    def with_descendant(args, **kwargs):
        if module in args:
            output = args[-1]
            # Execute the real preview first, then exercise an OS process-tree
            # leak. Keep the parent alive until the test owns the child handle.
            code = ("import os,sys,runpy,subprocess,time,pathlib\n"
                    "os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')\n"
                    f"sys.argv=[{module!r},{output!r}]\n"
                    f"runpy.run_module({module!r},run_name='__main__')\n"
                    f"subprocess.Popen([sys.executable,'-B','-c',{descendant!r}],stdin=subprocess.DEVNULL,"
                    "stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)\n"
                    "deadline=time.monotonic()+15\n"
                    f"while not pathlib.Path({str(release)!r}).exists() and time.monotonic()<deadline: time.sleep(.01)\n"
                    + ("time.sleep(60)\n" if stop == "timeout" else ""))
            child = original([args[0], "-B", "-c", code], **kwargs)
            children.append(child)
            reports.append(output)
            return child
        return original(args, **kwargs)

    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        endpoint, request = preview_request(client, trained_source, tmp_path, kind)
        baseline = client.post(endpoint, json=request)
        assert baseline.status_code == 200 and baseline.json()["valid"], baseline.text
        before = files(trained_source), files(tmp_path / "temporal"), client.get("/jobs").json()
        environment = dict(os.environ)
        handle = None
        with monkeypatch.context() as fault, ThreadPoolExecutor(max_workers=1) as executor:
            fault.setattr(subprocess, "Popen", with_descendant)
            future = executor.submit(client.post, endpoint, json=request)
            try:
                deadline = time.monotonic() + 20
                while (not marker.is_file() or not marker.read_text().isdigit()) and time.monotonic() < deadline:
                    assert not future.done(), future.result().text if future.done() else ""
                    time.sleep(.01)
                assert marker.is_file(), "owned descendant did not start"
                handle = _winapi.OpenProcess(0x00100001, False, int(marker.read_text()))
                assert _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT
                release.write_text("observer owns live descendant handle")
                response = future.result(timeout=50)
                assert response.status_code == 200, response.text
                if stop == "timeout":
                    assert not response.json()["valid"] and response.json()["report"] is None
                    assert response.json()["error_items"][0]["code"] == "CNN_TEMPORAL_SOURCE_TIMEOUT"
                else:
                    assert response.json() == baseline.json(), response.text
                assert _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_OBJECT_0, "preview returned while owned descendant remained live"
            finally:
                release.write_text("release owned parent during cleanup")
                if handle is not None:
                    try:
                        if _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT:
                            _winapi.TerminateProcess(handle, 73)
                            assert _winapi.WaitForSingleObject(handle, 5000) == _winapi.WAIT_OBJECT_0
                    finally:
                        _winapi.CloseHandle(handle)
                for child in children:
                    if child.poll() is None:
                        child.kill()
                    child.wait(timeout=5)
        assert reports and all(not Path(path).parent.exists() for path in reports)
        assert client.post(endpoint, json=request).json() == baseline.json()
        assert (files(trained_source), files(tmp_path / "temporal"), client.get("/jobs").json()) == before
        assert dict(os.environ) == environment


@pytest.mark.parametrize("kind", ["source", "graph"])
@pytest.mark.parametrize("operation", ["AssignProcessToJobObject", "QueryInformationJobObject"])
def test_preview_unknown_containment_never_returns_approval(trained_source, tmp_path, monkeypatch, kind, operation):
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        endpoint, request = preview_request(client, trained_source, tmp_path, kind)
        baseline = client.post(endpoint, json=request)
        assert baseline.status_code == 200 and baseline.json()["valid"], baseline.text
        before = files(trained_source), files(tmp_path / "temporal"), client.get("/jobs").json()
        native = ctypes.WinDLL
        calls = []

        def denied(*args):
            calls.append(True)
            ctypes.set_last_error(5)
            return 0

        class NativeFailure:
            def __init__(self, library):
                self.library = library

            def __getattr__(self, name):
                return denied if name == operation else getattr(self.library, name)

        def failing_dll(name, *args, **kwargs):
            library = native(name, *args, **kwargs)
            return NativeFailure(library) if str(name).lower() == "kernel32" else library

        with monkeypatch.context() as host:
            for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                host.setenv(key, "2")
            environment = dict(os.environ)
            with monkeypatch.context() as fault:
                fault.setattr(ctypes, "WinDLL", failing_dll)
                response = client.post(endpoint, json=request)
            assert response.status_code == 200, response.text
            assert not response.json()["valid"] and response.json()["report"] is None, response.text
            assert response.json()["error_items"][0]["code"] == "CNN_TEMPORAL_SOURCE_FAILED"
            assert calls, "native containment failure was not exercised"
            assert str(trained_source) not in response.text
            assert client.post(endpoint, json=request).json() == baseline.json()
            assert dict(os.environ) == environment
        assert (files(trained_source), files(tmp_path / "temporal"), client.get("/jobs").json()) == before
