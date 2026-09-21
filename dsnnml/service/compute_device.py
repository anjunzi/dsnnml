"""Compute-device discovery and admission for local production execution."""

from __future__ import annotations

import re
from typing import Any

_CUDA_PATTERN = re.compile(r"^cuda(?::([0-9]+))?$")
GPU_ACCELERATED_EXECUTION_SHAPES = frozenset(
    {
        "blackbox",
        "field_surrogate",
        "anomaly_detection",
        "grid_regression",
        "same_grid_temporal_v1",
        "joint_temporal_v1",
        "sac_simulation_v1",
    }
)
GPU_ACCELERATED_COMPONENTS = (
    "LSTMBlackbox",
    "FieldSurrogate",
    "GNNTopologyModel",
    "PINNConstraint",
    "PODDecoder",
    "TransformerAnomalyDetector",
    "CNNFieldEncoder",
)


class ComputeDeviceError(ValueError):
    """Stable device-admission failure consumed by HTTP adapters."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        requested: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.requested = requested
        self.details = dict(details or {})


class ComputeDeviceRuntime:
    """Hide PyTorch/CUDA discovery behind one admission interface."""

    def __init__(self, torch_module: Any = None) -> None:
        self._torch_module = torch_module

    def _torch(self):
        if self._torch_module is None:
            import torch

            self._torch_module = torch
        return self._torch_module

    def catalog(self) -> dict[str, Any]:
        torch = self._torch()
        cuda_version = getattr(getattr(torch, "version", None), "cuda", None)
        compiled = bool(cuda_version)
        available = False
        count = 0
        reason = ""
        if not compiled:
            reason = "installed PyTorch build is CPU-only"
        else:
            try:
                available = bool(torch.cuda.is_available())
                count = int(torch.cuda.device_count()) if available else 0
                if not available:
                    reason = "CUDA runtime or NVIDIA driver is unavailable"
            except Exception as exc:  # CUDA driver probing must not break /health.
                reason = f"CUDA probe failed: {type(exc).__name__}: {exc}"

        devices = [
            {
                "id": "cpu",
                "kind": "cpu",
                "index": None,
                "name": "CPU",
                "available": True,
                "total_memory_bytes": None,
                "compute_capability": "",
            }
        ]
        if available:
            for index in range(count):
                try:
                    properties = torch.cuda.get_device_properties(index)
                    capability = (
                        getattr(properties, "major", None),
                        getattr(properties, "minor", None),
                    )
                    capability_text = (
                        f"{capability[0]}.{capability[1]}" if None not in capability else ""
                    )
                    devices.append(
                        {
                            "id": f"cuda:{index}",
                            "kind": "cuda",
                            "index": index,
                            "name": str(getattr(properties, "name", f"CUDA {index}")),
                            "available": True,
                            "total_memory_bytes": int(getattr(properties, "total_memory", 0)),
                            "compute_capability": capability_text,
                        }
                    )
                except Exception as exc:
                    devices.append(
                        {
                            "id": f"cuda:{index}",
                            "kind": "cuda",
                            "index": index,
                            "name": f"CUDA {index}",
                            "available": False,
                            "total_memory_bytes": None,
                            "compute_capability": "",
                            "reason": f"device query failed: {type(exc).__name__}: {exc}",
                        }
                    )
        return {
            "schema_version": "1.0",
            "default_device": "cpu",
            "accepted_values": ["cpu", "gpu", "cuda", "cuda:N"],
            "torch_version": str(getattr(torch, "__version__", "unknown")),
            "cuda_compiled": compiled,
            "cuda_runtime_version": str(cuda_version or ""),
            "cuda_available": available and count > 0,
            "cuda_device_count": count,
            "cuda_unavailable_reason": reason,
            "gpu_accelerated_execution_shapes": sorted(GPU_ACCELERATED_EXECUTION_SHAPES),
            "gpu_accelerated_components": list(GPU_ACCELERATED_COMPONENTS),
            "devices": devices,
        }

    def resolve(self, requested: str) -> str:
        raw = str(requested or "").strip().lower()
        if raw == "gpu":
            raw = "cuda"
        if raw == "cpu":
            return "cpu"
        match = _CUDA_PATTERN.fullmatch(raw)
        if match is None:
            raise ComputeDeviceError(
                "INVALID_COMPUTE_DEVICE",
                "device must be cpu, gpu, cuda, or cuda:N",
                requested=str(requested),
                details={"accepted_values": ["cpu", "gpu", "cuda", "cuda:N"]},
            )
        catalog = self.catalog()
        if not catalog["cuda_available"]:
            raise ComputeDeviceError(
                "COMPUTE_DEVICE_UNAVAILABLE",
                "CUDA was requested but this algorithm runtime has no usable CUDA device",
                requested=str(requested),
                details={
                    "torch_version": catalog["torch_version"],
                    "cuda_compiled": catalog["cuda_compiled"],
                    "cuda_runtime_version": catalog["cuda_runtime_version"],
                    "reason": catalog["cuda_unavailable_reason"],
                },
            )
        index = int(match.group(1) or 0)
        if index >= int(catalog["cuda_device_count"]):
            raise ComputeDeviceError(
                "COMPUTE_DEVICE_UNAVAILABLE",
                f"CUDA device index {index} is unavailable",
                requested=str(requested),
                details={"cuda_device_count": catalog["cuda_device_count"]},
            )
        device_id = f"cuda:{index}"
        selected = next((item for item in catalog["devices"] if item["id"] == device_id), None)
        if selected is None or not selected["available"]:
            raise ComputeDeviceError(
                "COMPUTE_DEVICE_UNAVAILABLE",
                "Selected CUDA device did not pass device discovery",
                requested=str(requested),
                details={"device": device_id, "cuda_device_count": catalog["cuda_device_count"]},
            )
        return device_id

    def ensure_execution_shape(self, device: str, execution_shape: str) -> None:
        if device.startswith("cuda:") and execution_shape not in (GPU_ACCELERATED_EXECUTION_SHAPES):
            raise ComputeDeviceError(
                "COMPUTE_DEVICE_UNSUPPORTED",
                f"execution shape '{execution_shape}' is CPU-only",
                requested=device,
                details={
                    "execution_shape": execution_shape,
                    "gpu_accelerated_execution_shapes": sorted(GPU_ACCELERATED_EXECUTION_SHAPES),
                },
            )
