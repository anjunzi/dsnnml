# dsnnml/export/compat_check.py
"""多平台导出兼容性自检 —— ONNX 多 opset 矩阵验证（方案 5.4.2.2 / 5.4.2.4）。

部署到 x86/NVIDIA、ARM/昇腾、海光/DCU 等多平台前，先自检模型在多个 ONNX opset 版本上
都能**导出成功 + 结构合规（onnx.checker）+ 数值一致（vs PyTorch）**，输出兼容性矩阵报告。
本库保证导出件干净 + 兼容矩阵；实际硬件部署由平台侧。
"""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass

import numpy as np
import torch

from dsnnml.export.torchscript import torchscript_export


@dataclass
class OpsetResult:
    opset: int
    exported: bool
    checker_ok: bool
    max_diff: float
    error: str = ""

    @property
    def passed(self) -> bool:
        return self.exported and self.checker_ok and self.max_diff < 1e-4


@dataclass
class CompatReport:
    results: _typing.List[OpsetResult]

    @property
    def all_passed(self) -> bool:
        return all(r.passed for r in self.results)

    def format(self) -> str:
        lines = ["[ONNX opset 兼容矩阵]  opset  导出  checker  MaxDiff"]
        for r in self.results:
            flag = "PASS" if r.passed else "FAIL"
            lines.append(f"  opset{r.opset}  {r.exported!s:5s} {r.checker_ok!s:5s} "
                         f"{r.max_diff:.2e}  {flag}{(' '+r.error) if r.error else ''}")
        return "\n".join(lines)


def check_opset_compatibility(
    model: torch.nn.Module,
    dummy_inputs: tuple,
    *,
    opsets: _typing.Tuple[int, ...] = (15, 16, 17, 18),
    input_names: _typing.Union[_typing.List[str], None] = None,
    output_names: _typing.Union[_typing.List[str], None] = None,
    tmp_dir: _typing.Union[str, None] = None,
) -> CompatReport:
    """对 model 在多个 opset 上导出并校验，返回兼容矩阵。

    model 须 eval()；dummy_inputs 为 forward 的样例输入元组。
    """
    import tempfile
    from pathlib import Path

    import onnx
    import onnxruntime as ort

    model = model.eval()
    with torch.no_grad():
        ref = model(*dummy_inputs)
    ref_np = ref.detach().cpu().numpy()

    td = Path(tmp_dir or tempfile.mkdtemp(prefix="opset_compat_"))
    td.mkdir(parents=True, exist_ok=True)
    results: _typing.List[OpsetResult] = []
    for op in opsets:
        path = td / f"m_op{op}.onnx"
        exported = checker_ok = False
        max_diff = float("inf")
        err = ""
        try:
            torchscript_export(
                model, dummy_inputs, str(path),
                input_names=input_names, output_names=output_names,
                opset_version=op, dynamo=False,
            )
            exported = True
            onnx.checker.check_model(onnx.load(str(path)))
            checker_ok = True
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            feeds = {sess.get_inputs()[i].name: dummy_inputs[i].detach().cpu().numpy()
                     for i in range(len(dummy_inputs))}
            got = sess.run(None, feeds)[0]
            max_diff = float(np.abs(got - ref_np).max())
        except Exception as e:                            # noqa: BLE001
            err = type(e).__name__
        results.append(OpsetResult(opset=op, exported=exported,
                                   checker_ok=checker_ok, max_diff=max_diff, error=err))
    return CompatReport(results=results)
