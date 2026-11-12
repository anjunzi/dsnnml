"""Native containment failure is not semantic or recovery qualification."""

import copy
import ctypes
import os

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_graph import recipe
from tests.service.test_cnn_temporal_source import body, files
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_cnn_temporal_training import OPTIONS

pytestmark = pytest.mark.skipif(os.name != "nt", reason="actual Windows containment API")


@pytest.mark.parametrize("operation", ["AssignProcessToJobObject", "QueryInformationJobObject"])
def test_unknown_containment_rejects_and_preserves_host_and_run(trained_source, tmp_path, monkeypatch, operation):
    validation = body(tmp_path)
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        preview = client.post(f"/jobs/{trained_source.name}/cnn-temporal-source/validate", json=validation).json()
        assert preview["valid"], preview
        graph = recipe(trained_source.name, preview["report"]["source"]["source_identity"], validation["parameters"])
        graph["nodes"][1]["parameters"] = {**copy.deepcopy(OPTIONS), "epochs": 1}
        submitted = client.post("/production-orders", json={"name": "semantic containment denial",
            "device": "cpu", "recipe_snapshot": graph, "requested_delivery_format": "onnx",
            "data_bindings": {"cnn.training_data": validation["artifact"]},
            "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False}})
        assert submitted.status_code == 202, submitted.text
        job = submitted.json()["job_id"]
        assert _wait(client, job)["status"] == "succeeded"
        root = trained_source.parent / job
        before = files(root), files(trained_source), files(tmp_path)
        public = client.get(f"/jobs/{job}").json(), client.get(f"/jobs/{job}/events").json()
        # Exercise the OS failure, not a fabricated manager record or an
        # internal supervisor replacement. All other native operations are real.
        dll = ctypes.WinDLL
        calls = []
        def denied(*args):
            calls.append(operation)
            ctypes.set_last_error(5)
            return 0
        class NativeFailure:
            def __init__(self, library):
                self.library = library
            def __getattr__(self, name):
                return denied if name == operation else getattr(self.library, name)
        def failing_dll(name, *args, **kwargs):
            library = dll(name, *args, **kwargs)
            return NativeFailure(library) if str(name).lower() == "kernel32" else library
        with monkeypatch.context() as host:
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                host.setenv(name, "2")
            environment = dict(os.environ)
            endpoint = f"/jobs/{job}/cnn-temporal-semantics/validate"
            baseline = client.post(endpoint).json()
            assert baseline["status"] == "semantics_verified", baseline
            with monkeypatch.context() as fault:
                fault.setattr(ctypes, "WinDLL", failing_dll)
                response = client.post(endpoint)
                assert response.status_code == 200, response.text
                report = response.json()
                assert report["status"] == "incomplete", report
                assert report["issues"][0]["code"] == "SEMANTICS_FAILED"
                assert report["checks"] == [] and report["source_identity"] is None
                assert report["cleanup_allowed"] is report["training_performed"] is False
                assert str(root) not in response.text
            assert calls, "native rejection was not exercised"
            assert client.post(endpoint).json() == baseline  # slot released, no cached approval
            assert dict(os.environ) == environment
        assert (files(root), files(trained_source), files(tmp_path)) == before
        assert (client.get(f"/jobs/{job}").json(), client.get(f"/jobs/{job}/events").json()) == public
