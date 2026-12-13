"""Opt-in CUDA inference. A provider list alone is not execution evidence."""

import json
import re
import tempfile
import threading
from pathlib import Path

from .registry import MAX_MODEL_BYTES

CUDA_PROVIDER = "CUDAExecutionProvider"


def require_cuda(device):
    if not isinstance(device, str) or not re.fullmatch(r"cuda:(0|[1-9][0-9]{0,8})", device):
        raise ValueError("推理设备须为 cpu 或显式 cuda:N")
    # Load PyTorch's matching CUDA/cuDNN libraries before creating the ORT session.
    import torch

    # isort: split
    import onnxruntime as ort

    if CUDA_PROVIDER not in ort.get_available_providers():
        raise ValueError("当前 ONNX Runtime 缺少 CUDAExecutionProvider，拒绝降级到 CPU")
    index = int(device[5:])
    if not torch.cuda.is_available() or index >= torch.cuda.device_count():
        raise ValueError("请求的 CUDA 推理设备不可用")
    return index


def _kernel_summary(events):
    ops = {CUDA_PROVIDER: set(), "CPUExecutionProvider": set()}
    for event in events:
        if event.get("cat") != "Node" or not event.get("name", "").endswith("_kernel_time"):
            continue
        args = event.get("args", {})
        provider, op = args.get("provider"), args.get("op_name")
        if provider in ops and op and not op.startswith("Memcpy"):
            ops[provider].add(op)
    if not ops[CUDA_PROVIDER].difference({"Shape", "Size", "Reshape", "Identity", "Squeeze", "Unsqueeze"}):
        raise ValueError("未检测到 CUDA 计算算子，拒绝以 CPU 结果代替 GPU 推理")
    return sorted(ops[CUDA_PROVIDER]), sorted(ops["CPUExecutionProvider"])


class CudaOnnxSession:
    """Trusted self-contained ONNX bytes; verify the first actual run, not a synthetic warm-up."""

    def __init__(self, raw, *, device):
        if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_MODEL_BYTES:
            raise ValueError("需要不超过128MiB的自包含 ONNX 字节")
        index = require_cuda(device)
        import onnxruntime as ort

        self._device = device
        self._lock = threading.Lock()
        self._verified = False
        self._ops = ([], [])
        self._profile = tempfile.TemporaryDirectory(prefix="dsnnml-ort-")
        options = ort.SessionOptions()
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(self._profile.name) / "first")
        try:
            self._session = ort.InferenceSession(raw, sess_options=options, providers=[
                # Bound cuDNN convolution workspace on small cards (not a total GPU memory cap).
                (CUDA_PROVIDER, {"device_id": index, "use_tf32": 0, "cudnn_conv_use_max_workspace": 0})])
            self._session.disable_fallback()
            selected = self._session.get_provider_options().get(CUDA_PROVIDER, {})
            if (self._session.get_providers()[:1] != [CUDA_PROVIDER]
                    or str(selected.get("device_id")) != str(index)):
                self._session.end_profiling()
                raise ValueError("CUDAExecutionProvider 未绑定到指定设备，拒绝降级")
        except Exception:
            self._profile.cleanup()
            raise

    def get_inputs(self):
        return self._session.get_inputs()

    def get_outputs(self):
        return self._session.get_outputs()

    def execution_info(self):
        with self._lock:
            return dict(device=self._device, provider=CUDA_PROVIDER,
                        cuda_ops=list(self._ops[0]), cpu_ops=list(self._ops[1]))

    def run(self, output_names, feeds):
        if not self._verified:
            with self._lock:
                if not self._verified:
                    if self._profile is None:
                        raise ValueError("CUDA 首次执行证明失败，须重新创建会话")
                    with self._profile:
                        self._profile = None
                        try:
                            result = self._session.run(output_names, feeds)
                        finally:
                            profile = self._session.end_profiling()
                        self._ops = _kernel_summary(json.loads(Path(profile).read_bytes()))
                    self._verified = True
                    return result
        return self._session.run(output_names, feeds)
