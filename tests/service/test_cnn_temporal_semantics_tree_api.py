"""Owned Windows descendant evidence through the approved read-only HTTP seam."""

import copy
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_graph import recipe
from tests.service.test_cnn_temporal_source import body, files
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_cnn_temporal_training import OPTIONS

pytestmark = pytest.mark.skipif(os.name != "nt", reason="actual Windows owned process-tree observation")


@pytest.mark.parametrize("stop", ["completion", "timeout"])
def test_successful_semantic_observation_does_not_leave_live_descendant(trained_source, tmp_path, monkeypatch, stop):
    import _winapi

    validation = body(tmp_path)
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        preview = client.post(f"/jobs/{trained_source.name}/cnn-temporal-source/validate", json=validation).json()
        assert preview["valid"], preview
        graph = recipe(trained_source.name, preview["report"]["source"]["source_identity"], validation["parameters"])
        graph["nodes"][1]["parameters"] = {**copy.deepcopy(OPTIONS), "epochs": 1}
        submitted = client.post("/production-orders", json={"name": "owned semantic tree acceptance",
            "device": "cpu", "recipe_snapshot": graph, "requested_delivery_format": "onnx",
            "data_bindings": {"cnn.training_data": validation["artifact"]},
            "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False}})
        assert submitted.status_code == 202, submitted.text
        job = submitted.json()["job_id"]
        assert _wait(client, job)["status"] == "succeeded"
        root = trained_source.parent / job
        before = files(root), files(trained_source)
        public = client.get(f"/jobs/{job}").json(), client.get(f"/jobs/{job}/events").json()
        environment = dict(os.environ)
        marker, release = tmp_path / "owned-descendant.pid", tmp_path / "observer-ready"
        original_popen = subprocess.Popen
        descendant = ("import os,pathlib,time; "
                      f"pathlib.Path({str(marker)!r}).write_text(str(os.getpid())); time.sleep(90)")
        launched = []
        def popen(args, **kwargs):
            if "dsnnml.service.cnn_temporal_semantics_process" in args:
                # System-boundary fault: run the real semantic module, then
                # leave a real child alive after its parent exits successfully.
                module = "dsnnml.service.cnn_temporal_semantics_process"
                code = ("import os,sys,runpy,subprocess,time,pathlib\n"
                        "sys.stdin.buffer.read(64)\n"
                        f"sys.argv = [{module!r}, {args[-2]!r}, {args[-1]!r}]\n"
                        f"runpy.run_module({module!r}, run_name='__main__')\n"
                        f"subprocess.Popen([sys.executable,'-B','-c',{descendant!r}], stdin=subprocess.DEVNULL, "
                        "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)\n"
                        "deadline=time.monotonic()+15\n"
                        f"while not pathlib.Path({str(release)!r}).exists() and time.monotonic()<deadline: time.sleep(.01)\n"
                        + ("time.sleep(60)\n" if stop == "timeout" else ""))
                launched.append(args[-1])
                args = [args[0], "-B", "-c", code]
            return original_popen(args, **kwargs)
        handle = None
        with monkeypatch.context() as fault, ThreadPoolExecutor(max_workers=1) as executor:
            fault.setattr(subprocess, "Popen", popen)
            future = executor.submit(client.post, f"/jobs/{job}/cnn-temporal-semantics/validate")
            try:
                deadline = time.monotonic() + 20
                while (not marker.is_file() or not marker.read_text().isdigit()) and time.monotonic() < deadline:
                    assert not future.done(), future.result().text if future.done() else ""
                    time.sleep(.01)
                assert marker.is_file(), "owned descendant did not start"
                # Keep the OS handle while the child is alive; never rediscover
                # or terminate an unrelated process by a stale PID.
                handle = _winapi.OpenProcess(0x00100001, False, int(marker.read_text()))
                assert _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT
                release.write_text("observer holds owned handle")
                response = future.result(timeout=50)
                assert response.status_code == 200, response.text
                if stop == "timeout":
                    assert response.json()["status"] == "incomplete", response.text
                    assert response.json()["issues"][0]["code"] == "SEMANTICS_TIMEOUT"
                else:
                    assert response.json()["status"] == "semantics_verified", response.text
                assert _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_OBJECT_0, "semantic HTTP returned with a live descendant"
            finally:
                release.write_text("release owned parent on assertion failure")
                if handle is not None:
                    try:
                        if _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT:
                            _winapi.TerminateProcess(handle, 73)
                            assert _winapi.WaitForSingleObject(handle, 5000) == _winapi.WAIT_OBJECT_0
                    finally:
                        _winapi.CloseHandle(handle)
        assert len(launched) == 1
        assert not Path(launched[0]).parent.exists()
        assert (files(root), files(trained_source)) == before
        assert (client.get(f"/jobs/{job}").json(), client.get(f"/jobs/{job}/events").json()) == public
        assert dict(os.environ) == environment
