# dsnnml/export/onnx_validator.py
"""
验证 PyTorch step() 和 ONNX step model 推理结果的数值一致性。

测试策略：随机初始化输入，模拟连续 N 步推理，
每步比较 PyTorch 和 ONNX 的所有输出（y_t + 所有 h/c 状态）。
"""

from __future__ import annotations

import logging
import typing as _typing
from dataclasses import dataclass, field

import numpy as np
import onnxruntime as ort
import torch

from dsnnml.export.step_wrapper import ONNXStepWrapper
from dsnnml.models.lstm_blackbox import LSTMBlackbox

logger = logging.getLogger(__name__)


@dataclass
class ConsistencyReport:
    passed: bool
    max_abs_diff: float
    mean_abs_diff: float
    max_rel_diff: float
    rtol: float
    atol: float
    num_steps_tested: int
    failed_outputs: _typing.List[str]
    details: _typing.Dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        status = "✓ PASSED" if self.passed else "✗ FAILED"
        lines = [
            f"ONNX Consistency Validation  {status}",
            f"  steps tested:   {self.num_steps_tested}",
            f"  tolerance:      |t-o| <= atol + rtol·|t|  "
            f"(rtol={self.rtol:.1e}, atol={self.atol:.1e})",
            f"  max_abs_diff:   {self.max_abs_diff:.2e}",
            f"  max_rel_diff:   {self.max_rel_diff:.2e}",
            f"  mean_abs_diff:  {self.mean_abs_diff:.2e}",
        ]
        if self.failed_outputs:
            lines.append(f"  failed outputs: {self.failed_outputs}")
        for k, v in self.details.items():
            lines.append(f"  {k}: {v:.2e}")
        return "\n".join(lines)


class ONNXConsistencyValidator:
    """
    数值一致性验证器（PyTorch step vs ONNX step）。

    判据采用 numpy allclose 语义的联合容差：|t - o| <= atol + rtol·|t|。
    纯绝对阈值无法同时适配量级悬殊的物理量输出（如 F~5e4 N 与 SFC~2e-5 kg/Ns）：
    反归一化会把 fp32 的相对误差放大成物理量级的绝对误差，因此用相对容差判定保真度，
    atol 兜底处理接近 0 的输出。

    threshold 即相对容差 rtol（保留旧参数名）。
    """

    def __init__(self, threshold: float = 1e-4, atol: float = 1e-5):
        self.rtol = threshold
        self.atol = atol

    def validate(
        self,
        pytorch_model: LSTMBlackbox,
        onnx_path: str,
        num_steps: int = 200,
        device: str = "cpu",
    ) -> ConsistencyReport:
        torch_device = torch.device(device)
        pytorch_model = pytorch_model.eval().to(torch_device)
        wrapper = ONNXStepWrapper(pytorch_model)
        ort_session = self._create_session(onnx_path, device)

        hidden_dims = pytorch_model.config.hidden_dims

        # 初始化状态（全零）
        ort_h = [np.zeros((1, 1, d), dtype=np.float32) for d in hidden_dims]
        ort_c = [np.zeros((1, 1, d), dtype=np.float32) for d in hidden_dims]
        torch_hc: _typing.List[torch.Tensor] = []
        for d in hidden_dims:
            torch_hc.append(torch.zeros(1, 1, d, device=torch_device))
            torch_hc.append(torch.zeros(1, 1, d, device=torch_device))

        all_abs_diffs: _typing.List[float] = []
        max_rel_diff = 0.0
        per_output_max: _typing.Dict[str, float] = {}
        failed_outputs: _typing.List[str] = []
        output_names = wrapper.output_names()

        for _ in range(num_steps):
            x_t = torch.randn(1, pytorch_model.config.input_dim, device=torch_device)

            # PyTorch 推理
            with torch.no_grad():
                torch_outputs = wrapper(x_t, *torch_hc)

            # ONNX Runtime 推理
            ort_inputs: _typing.Dict[str, np.ndarray] = {"x_t": x_t.cpu().numpy()}
            for i in range(len(hidden_dims)):
                ort_inputs[f"h_{i}"] = ort_h[i]
                ort_inputs[f"c_{i}"] = ort_c[i]
            ort_outputs = ort_session.run(None, ort_inputs)

            # 比较：联合容差 |t-o| <= atol + rtol·|t|
            for i, name in enumerate(output_names):
                t_val = torch_outputs[i].cpu().numpy()
                o_val = ort_outputs[i]
                abs_diff = np.abs(t_val - o_val)
                max_abs = float(abs_diff.max())
                all_abs_diffs.append(max_abs)
                per_output_max[name] = max(per_output_max.get(name, 0.0), max_abs)

                rel = abs_diff / (np.abs(t_val) + self.atol)
                max_rel_diff = max(max_rel_diff, float(rel.max()))

                if np.any(abs_diff > self.atol + self.rtol * np.abs(t_val)) \
                        and name not in failed_outputs:
                    failed_outputs.append(name)

            # 更新状态
            torch_hc = list(torch_outputs[1:])
            for i in range(len(hidden_dims)):
                ort_h[i] = ort_outputs[1 + 2 * i]
                ort_c[i] = ort_outputs[2 + 2 * i]

        max_diff = max(all_abs_diffs) if all_abs_diffs else 0.0
        mean_diff = float(np.mean(all_abs_diffs)) if all_abs_diffs else 0.0

        report = ConsistencyReport(
            passed=len(failed_outputs) == 0,
            max_abs_diff=max_diff,
            mean_abs_diff=mean_diff,
            max_rel_diff=max_rel_diff,
            rtol=self.rtol,
            atol=self.atol,
            num_steps_tested=num_steps,
            failed_outputs=failed_outputs,
            details={f"max_abs_diff_{k}": v for k, v in per_output_max.items()},
        )
        logger.info("\n" + report.summary())
        return report

    def _create_session(self, onnx_path: str, device: str) -> ort.InferenceSession:
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if device == "cuda"
            else ["CPUExecutionProvider"]
        )
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(onnx_path, sess_options=opts, providers=providers)
