# dsnnml — Domain-Specific Neural Network Mechanism Library
__version__ = "0.1.12"

# ── torch.onnx.export 兼容垫片（Python 3.8 / torch 2.4 支持）────────────────
# 代码库统一以 `torch.onnx.export(..., dynamo=False)` 锁定 TorchScript 导出器
# （torch≥2.6 引入该参数，torch 2.9 起 dynamo 成为默认，必须显式关闭）。
# Python 3.8 环境只能安装 torch≤2.4——该版本 export 无 `dynamo` 形参且默认即
# TorchScript 导出器，语义等价；此垫片在旧 torch 上静默吞掉该参数，单点兜底，
# 避免在 15+ 个调用点逐一做版本分支。新 torch（≥2.6）不受影响。
import inspect as _inspect

try:
    import torch as _torch
except ModuleNotFoundError as _exc:
    # Operational modules (for example deployment preflight) intentionally use
    # only the standard library and must remain usable on an unprovisioned host.
    # Do not hide a broken Torch installation whose own dependency is missing.
    if _exc.name != "torch":
        raise
    _torch = None

if _torch is not None and "dynamo" not in _inspect.signature(_torch.onnx.export).parameters:
    _orig_onnx_export = _torch.onnx.export

    def _export_compat(*args, **kwargs):
        kwargs.pop("dynamo", None)          # 旧 torch 默认即 TorchScript，语义等价
        return _orig_onnx_export(*args, **kwargs)

    _torch.onnx.export = _export_compat

del _inspect, _torch
