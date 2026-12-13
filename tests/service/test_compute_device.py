from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.compute_device import (
    ComputeDeviceError,
    ComputeDeviceRuntime,
)


class _Version:
    def __init__(self, cuda):
        self.cuda = cuda


class _Properties:
    name = "Test GPU"
    total_memory = 8 * 1024**3
    major = 8
    minor = 6


class _Cuda:
    def __init__(self, available, count=0):
        self._available = available
        self._count = count

    def is_available(self):
        return self._available

    def device_count(self):
        return self._count

    def get_device_properties(self, index):
        if index >= self._count:
            raise IndexError(index)
        return _Properties()


class _Torch:
    def __init__(self, *, cuda_version=None, available=False, count=0):
        self.__version__ = "2.4.1-test"
        self.version = _Version(cuda_version)
        self.cuda = _Cuda(available, count)


def _gpu_runtime():
    return ComputeDeviceRuntime(
        _Torch(cuda_version="12.1", available=True, count=2)
    )


def test_cpu_only_catalog_explains_why_cuda_is_unavailable():
    runtime = ComputeDeviceRuntime(_Torch())

    catalog = runtime.catalog()

    assert catalog["devices"][0]["id"] == "cpu"
    assert catalog["cuda_compiled"] is False
    assert catalog["cuda_available"] is False
    assert catalog["cuda_unavailable_reason"] == "installed PyTorch build is CPU-only"
    with pytest.raises(ComputeDeviceError) as caught:
        runtime.resolve("cuda")
    assert caught.value.code == "COMPUTE_DEVICE_UNAVAILABLE"


def test_cuda_aliases_are_normalized_and_device_index_is_checked():
    runtime = _gpu_runtime()

    assert runtime.resolve("gpu") == "cuda:0"
    assert runtime.resolve("cuda") == "cuda:0"
    assert runtime.resolve("CUDA:1") == "cuda:1"
    catalog = runtime.catalog()
    assert catalog["cuda_device_count"] == 2
    assert catalog["devices"][1] == {
        "id": "cuda:0",
        "kind": "cuda",
        "index": 0,
        "name": "Test GPU",
        "available": True,
        "total_memory_bytes": 8 * 1024**3,
        "compute_capability": "8.6",
    }
    with pytest.raises(ComputeDeviceError) as caught:
        runtime.resolve("cuda:2")
    assert caught.value.code == "COMPUTE_DEVICE_UNAVAILABLE"


def test_invalid_device_and_cpu_only_execution_shape_are_rejected():
    runtime = _gpu_runtime()

    with pytest.raises(ComputeDeviceError) as caught:
        runtime.resolve("mps")
    assert caught.value.code == "INVALID_COMPUTE_DEVICE"
    with pytest.raises(ComputeDeviceError) as caught:
        runtime.ensure_execution_shape("cuda:0", "reduction")
    assert caught.value.code == "COMPUTE_DEVICE_UNSUPPORTED"
    with pytest.raises(ComputeDeviceError) as caught:
        runtime.ensure_execution_shape("cuda:0", "reconstruction")
    assert caught.value.code == "COMPUTE_DEVICE_UNSUPPORTED"
    runtime.ensure_execution_shape("cuda:0", "blackbox")
    runtime.ensure_execution_shape("cpu", "reduction")


def test_device_capability_endpoint_uses_structured_schema(tmp_path):
    import onnxruntime as ort

    app = create_app(jobs_dir=tmp_path, compute_devices=_gpu_runtime())
    with TestClient(app) as client:
        response = client.get("/capabilities/devices")

    assert response.status_code == 200
    payload = response.json()
    assert payload["schema_version"] == "1.0"
    assert payload["cuda_available"] is True
    assert payload["onnxruntime_providers"] == ort.get_available_providers()
    assert {"joint_temporal_v1", "sac_simulation_v1"} <= set(payload["gpu_accelerated_execution_shapes"])
    assert {"JointTemporalField", "SACAgent"} <= set(payload["gpu_accelerated_components"])
    assert [item["id"] for item in payload["devices"]] == ["cpu", "cuda:0", "cuda:1"]


def test_reduction_order_rejects_cuda_before_job_creation(tmp_path):
    request_path = (
        Path(__file__).resolve().parents[2]
        / "sample_data"
        / "minimal_reduction_rom"
        / "production_order.pod.local.json"
    )
    request = json.loads(request_path.read_text(encoding="utf-8"))
    request["device"] = "cuda"
    request["idempotency_key"] = "test-reduction-cuda-rejection"
    app = create_app(jobs_dir=tmp_path / "jobs", compute_devices=_gpu_runtime())

    with TestClient(app) as client:
        response = client.post("/production-orders", json=request)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "COMPUTE_DEVICE_UNSUPPORTED"
    assert list((tmp_path / "jobs").glob("*/status.json")) == []


def test_grid_regression_advertises_and_accepts_cpu_and_cuda():
    runtime = _gpu_runtime()
    catalog = runtime.catalog()
    assert "grid_regression" in catalog["gpu_accelerated_execution_shapes"]
    assert "CNNFieldEncoder" in catalog["gpu_accelerated_components"]
    runtime.ensure_execution_shape("cpu", "grid_regression")
    runtime.ensure_execution_shape(runtime.resolve("cuda:1"), "grid_regression")


def test_individual_gpu_probe_failure_blocks_only_that_device(tmp_path, monkeypatch):
    from tests.service.test_cnn_api import _dataset, _request

    runtime = _gpu_runtime()
    def properties(index):
        if index == 1:
            raise RuntimeError("private device query detail")
        return _Properties()
    monkeypatch.setattr(runtime._torch().cuda, "get_device_properties", properties)
    assert runtime.catalog()["cuda_available"] is True
    assert runtime.resolve("cuda:0") == "cuda:0"
    with pytest.raises(ComputeDeviceError) as caught:
        runtime.resolve("cuda:1")
    assert caught.value.code == "COMPUTE_DEVICE_UNAVAILABLE"
    assert "private" not in str(caught.value.details)
    path = tmp_path / "data.npz"
    _dataset(path)
    request = _request(path)
    request["device"] = "cuda:1"
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", compute_devices=runtime)) as client:
        result = client.post("/production-orders", json=request)
        assert result.status_code == 422
        assert result.json()["error"]["code"] == "COMPUTE_DEVICE_UNAVAILABLE"
        assert client.get("/jobs").json()["jobs"] == []
