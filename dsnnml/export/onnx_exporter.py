# dsnnml/export/onnx_exporter.py
"""
将 LSTMBlackbox 导出为 ONNX 格式。

导出两个模型：
  blackbox_step.onnx   — FMU 实时推理，单步有状态
  blackbox_train.onnx  — 批量评估，完整序列（可选）
"""

from __future__ import annotations

import logging
import typing as _typing
from dataclasses import dataclass, field
from pathlib import Path

import onnx
import torch

from dsnnml.export.step_wrapper import ONNXStepWrapper
from dsnnml.export.torchscript import torchscript_export
from dsnnml.models.lstm_blackbox import LSTMBlackbox

logger = logging.getLogger(__name__)


@dataclass
class ONNXExportConfig:
    opset: int = 18
    simplify: bool = True
    export_training_model: bool = True
    device: str = "cpu"


@dataclass
class ExportReport:
    step_model_path: str
    training_model_path: _typing.Union[str, None]
    opset: int
    input_names: _typing.List[str]
    output_names: _typing.List[str]
    model_size_mb: float
    simplify_applied: bool
    warnings: _typing.List[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            "ONNX Export Report",
            f"  step model:     {self.step_model_path}",
            f"  training model: {self.training_model_path or '(not exported)'}",
            f"  opset:          {self.opset}",
            f"  size:           {self.model_size_mb:.2f} MB",
            f"  simplified:     {self.simplify_applied}",
            f"  inputs:         {self.input_names}",
            f"  outputs:        {self.output_names}",
        ]
        for w in self.warnings:
            lines.append(f"  ⚠ {w}")
        return "\n".join(lines)


class ONNXExporter:
    def __init__(self, config: _typing.Union[ONNXExportConfig, None] = None):
        self.config = config or ONNXExportConfig()
        self._device = torch.device(self.config.device)

    def export(self, model: LSTMBlackbox, output_dir: _typing.Union[str, Path]) -> ExportReport:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        model = model.eval().to(self._device)
        warnings: _typing.List[str] = []

        step_path = output_dir / "blackbox_step.onnx"
        self._export_step_model(model, step_path)

        simplified = False
        if self.config.simplify:
            simplified = self._simplify(step_path)
            if not simplified:
                warnings.append("onnxsim 简化失败，使用原始模型")

        train_path: _typing.Union[Path, None] = None
        if self.config.export_training_model:
            train_path = output_dir / "blackbox_train.onnx"
            self._export_training_model(model, train_path)

        wrapper = ONNXStepWrapper(model)
        size_mb = step_path.stat().st_size / (1024 * 1024)

        report = ExportReport(
            step_model_path=str(step_path),
            training_model_path=str(train_path) if train_path else None,
            opset=self.config.opset,
            input_names=wrapper.input_names(),
            output_names=wrapper.output_names(),
            model_size_mb=size_mb,
            simplify_applied=simplified,
            warnings=warnings,
        )
        logger.info("\n" + report.summary())
        return report

    def _export_step_model(self, model: LSTMBlackbox, output_path: Path) -> None:
        wrapper = ONNXStepWrapper(model).to(self._device)
        dummy_inputs = wrapper.dummy_inputs(self._device)

        dynamic_axes: _typing.Dict[str, _typing.Dict[int, str]] = {}
        for name in wrapper.input_names() + wrapper.output_names():
            # batch_first applies to x/y, not LSTM h/c: states are (1, B, H).
            dynamic_axes[name] = {0 if name in {"x_t", "y_t"} else 1: "batch"}

        with torch.no_grad():
            torchscript_export(
                model=wrapper,
                args=dummy_inputs,
                f=str(output_path),
                input_names=wrapper.input_names(),
                output_names=wrapper.output_names(),
                dynamic_axes=dynamic_axes,
                opset_version=self.config.opset,
                do_constant_folding=True,
                export_params=True,
                dynamo=False,  # 用旧版 TorchScript 导出器：支持可变参数签名 + dynamic_axes
            )

        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)
        logger.info(f"Step model exported and verified: {output_path}")

    def _export_training_model(self, model: LSTMBlackbox, output_path: Path) -> None:
        cfg = model.config
        dummy_x = torch.randn(4, cfg.seq_len, cfg.input_dim, device=self._device)

        with torch.no_grad():
            torchscript_export(
                model=model,
                args=(dummy_x,),
                f=str(output_path),
                input_names=["x"],
                output_names=["y"],
                dynamic_axes={
                    "x": {0: "batch", 1: "seq_len"},
                    "y": {0: "batch", 1: "seq_len"},
                },
                opset_version=self.config.opset,
                do_constant_folding=True,
                dynamo=False,  # 用旧版 TorchScript 导出器：支持 dynamic_axes
            )

        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)
        logger.info(f"Training model exported and verified: {output_path}")

    def _simplify(self, onnx_path: Path) -> bool:
        try:
            import onnxsim
            model = onnx.load(str(onnx_path))
            simplified, ok = onnxsim.simplify(model)
            if ok:
                onnx.save(simplified, str(onnx_path))
                logger.info(f"onnxsim 简化成功: {onnx_path}")
                return True
            logger.warning("onnxsim 返回 ok=False")
            return False
        except ImportError:
            logger.warning("onnxsim 未安装，跳过简化")
            return False
        except Exception as e:
            logger.warning(f"onnxsim 异常: {e}")
            return False
