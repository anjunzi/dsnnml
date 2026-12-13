"""Compute-device discovery and admission for local production execution."""

from __future__ import annotations

import re
import sys
import typing as _typing
from typing import Any

_CUDA_PATTERN = re.compile(r"^cuda(?::([0-9]+))?$")
GPU_ACCELERATED_EXECUTION_SHAPES = frozenset(
    {
        "blackbox",
        "field_surrogate",
        "anomaly_detection",
        "grid_regression",
        "cnn_temporal_v1",
        "same_grid_temporal_v1",
        "joint_temporal_v1",
        "sac_simulation_v1",
        *(("image_classification_v1",) if sys.platform == "linux" else ()),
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
    "JointTemporalField",
    "SACAgent",
    *(("ResNet18ImageClassifier",) if sys.platform == "linux" else ()),
)


def is_resolved_training_device(device):
    """Only canonical IDs after discovery, never aliases or automatic selection."""
    return device == "cpu" or (isinstance(device, str) and re.fullmatch(r"cuda:(0|[1-9][0-9]*)", device) is not None)


class ComputeDeviceError(ValueError):
    """Stable device-admission failure consumed by HTTP adapters."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        requested: str,
        details: _typing.Union[_typing.Dict[str, Any], None] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.requested = requested
        self.details = dict(details or {})


def ensure_candidate_device(recipe, requested):
    """Static candidate restriction before any hardware discovery."""
    from dsnnml.domain.algorithm_definition import CONTRACTS

    nodes = (recipe or {}).get("nodes", [])
    if any(node.get("component") == "ModalTruncationCompensator" for node in nodes) and requested.strip().lower() != "cpu":
        raise ComputeDeviceError("COMPUTE_DEVICE_UNSUPPORTED",
                                 "模态截断补偿仅支持显式CPU，不探测GPU或自动降级。", requested=requested)
    if any(node.get("component") == "SACAgent" and node.get("parameters", {}).get("checkpoint_interval_steps", 0)
           for node in nodes) and requested.strip().lower() != "cpu":
        raise ComputeDeviceError("COMPUTE_DEVICE_UNSUPPORTED", "SAC完整步恢复仅支持显式CPU，不探测GPU。", requested=requested)
    if any(node.get("component") == "JointTemporalField"
           and node.get("parameters", {}).get("checkpoint_interval_batches", 0)
           for node in nodes) and requested.strip().lower() != "cpu":
        raise ComputeDeviceError("COMPUTE_DEVICE_UNSUPPORTED",
                                 "Joint批次恢复仅支持显式CPU，不探测GPU或自动降级。", requested=requested)
    if any(node.get("component") == "GNNTopologyModel"
           and node.get("parameters", {}).get("checkpoint_interval_batches", 0)
           for node in nodes) and requested.strip().lower() != "cpu":
        raise ComputeDeviceError("COMPUTE_DEVICE_UNSUPPORTED", "GNN候选批次恢复仅支持显式CPU，不探测GPU或自动降级。", requested=requested)
    if any(node.get("component") == "LSTMBlackbox"
           and node.get("parameters", {}).get("checkpoint_interval_batches", 0)
           for node in nodes) and requested.strip().lower() != "cpu":
        raise ComputeDeviceError("COMPUTE_DEVICE_UNSUPPORTED",
                                 "LSTM批次恢复仅支持显式CPU，不探测GPU或自动降级。", requested=requested)
    if any(node.get("component") == "TransformerAnomalyDetector"
           and node.get("parameters", {}).get("checkpoint_interval_batches", 0)
           for node in nodes) and requested.strip().lower() != "cpu":
        raise ComputeDeviceError("COMPUTE_DEVICE_UNSUPPORTED",
                                 "Transformer 批次恢复仅支持显式 CPU；不探测 GPU，不自动降级。",
                                 requested=requested)
    if any(node.get("component") in {"PODProjection", "PODIdentification"} for node in nodes) and requested.strip().lower() != "cpu":
        raise ComputeDeviceError("COMPUTE_DEVICE_UNSUPPORTED", "POD投影/辨识仅支持显式CPU。", requested=requested)
    if (any(node.get("component") == "PINNConstraint" for node in nodes)
            and any(node.get("component") == "LSTMBlackbox" and "incremental" in node.get("parameters", {}) for node in nodes)
            and requested.strip().lower() != "cpu"):
        raise ComputeDeviceError("COMPUTE_DEVICE_UNSUPPORTED", "LSTM物理候选仅支持显式CPU，不探测GPU或自动降级。", requested=requested)
    if any(node.get("component") == "SACAgent" and "component_definition" in node.get("parameters", {})
           for node in (recipe or {}).get("nodes", [])) and requested.strip().lower() != "cpu":
        value = requested.strip().lower()
        gpu = value == "gpu" or _CUDA_PATTERN.fullmatch(value) is not None
        raise ComputeDeviceError("COMPUTE_DEVICE_UNSUPPORTED" if gpu else "INVALID_COMPUTE_DEVICE",
            "自定义 SAC 首版仅支持 CPU；不探测 GPU，不自动降级。", requested=requested)
    if any(node.get("component") in CONTRACTS and "component_definition" in node.get("parameters", {})
           for node in (recipe or {}).get("nodes", [])) and requested.strip().lower() != "cpu":
        value = requested.strip().lower()
        gpu = value == "gpu" or _CUDA_PATTERN.fullmatch(value) is not None
        raise ComputeDeviceError("COMPUTE_DEVICE_UNSUPPORTED" if gpu else "INVALID_COMPUTE_DEVICE",
            "派生算法配置首版仅支持独立 CPU 拟合，不探测 GPU 或自动降级。", requested=requested)
    if any(node.get("component") == "GNNTopologyModel" and "component_definition" in node.get("parameters", {})
           for node in (recipe or {}).get("nodes", [])) and requested.strip().lower() != "cpu":
        value = requested.strip().lower()
        gpu = value == "gpu" or _CUDA_PATTERN.fullmatch(value) is not None
        raise ComputeDeviceError("COMPUTE_DEVICE_UNSUPPORTED" if gpu else "INVALID_COMPUTE_DEVICE",
            "自定义 GNN 首版仅支持 CPU；不探测 GPU，不自动降级。", requested=requested)
    if any(node.get("component") == "TransformerAnomalyDetector" and "component_definition" in node.get("parameters", {})
           for node in (recipe or {}).get("nodes", [])) and requested.strip().lower() != "cpu":
        value = requested.strip().lower()
        gpu = value == "gpu" or _CUDA_PATTERN.fullmatch(value) is not None
        raise ComputeDeviceError("COMPUTE_DEVICE_UNSUPPORTED" if gpu else "INVALID_COMPUTE_DEVICE",
            "自定义 Transformer 首版仅支持 CPU；不探测 GPU，不自动降级。", requested=requested)
    if any(node.get("component") == "LSTMBlackbox" and "component_definition" in node.get("parameters", {})
           for node in nodes) and requested.strip().lower() != "cpu":
        if len(nodes) == 2 and {node.get("component") for node in nodes} == {"CNNFieldEncoder", "LSTMBlackbox"}:
            from dsnnml.domain.cnn_temporal_graph import normalize_cnn_temporal_recipe

            normalize_cnn_temporal_recipe(recipe)
            return
        value = requested.strip().lower()
        gpu = value == "gpu" or _CUDA_PATTERN.fullmatch(value) is not None
        raise ComputeDeviceError("COMPUTE_DEVICE_UNSUPPORTED" if gpu else "INVALID_COMPUTE_DEVICE",
            "自定义 LSTM 首版仅支持 CPU；不探测 GPU，不自动降级。", requested=requested)
    if any(node.get("component") == "FieldSurrogate" and "incremental" in node.get("parameters", {})
           for node in (recipe or {}).get("nodes", [])) and requested.strip().lower() != "cpu":
        value = requested.strip().lower()
        gpu = value == "gpu" or _CUDA_PATTERN.fullmatch(value) is not None
        raise ComputeDeviceError("COMPUTE_DEVICE_UNSUPPORTED" if gpu else "INVALID_COMPUTE_DEVICE",
            "FieldSurrogate 候选训练当前仅支持 CPU；不探测 GPU，不自动降级。", requested=requested)


class ComputeDeviceRuntime:
    """Hide PyTorch/CUDA discovery behind one admission interface."""

    def __init__(self, torch_module: Any = None) -> None:
        self._torch_module = torch_module

    def _torch(self):
        if self._torch_module is None:
            import torch

            self._torch_module = torch
        return self._torch_module

    def catalog(self) -> _typing.Dict[str, Any]:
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
