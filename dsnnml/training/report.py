# dsnnml/training/report.py
"""
模型卡片生成（你 → 后端的交付物之一）。

训练完成后产出一份 JSON 模型卡片，汇总：身份信息、架构规格、归一化统计量、
训练超参与结果、测试集评估指标（逐变量 + 汇总）、物理约束达标情况。
后端据此入库模型注册表 / 展示模型详情页。

设计：纯数据汇总，无副作用以外的逻辑；接受已经算好的 MetricResult 和
TrainingResult，不重新跑评估。schema_version 便于后端做兼容演进。
"""

from __future__ import annotations

import json
import typing as _typing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dsnnml.training.evaluation_contract import regression_evaluation
from dsnnml.training.metrics import MetricResult

SCHEMA_VERSION = "1.0"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class ModelCard:
    """模型卡片数据结构，可序列化为 JSON。"""

    schema_version: str
    generated_at: str
    job_id: str
    subject_id: str
    subject_name: str
    architecture: str
    framework: str
    num_params: int
    input_variables: _typing.List[str]
    output_variables: _typing.List[str]
    normalization: _typing.Dict[str, Any]
    training: _typing.Dict[str, Any]
    evaluation: _typing.Dict[str, Any]
    physics: _typing.Dict[str, Any] = field(default_factory=dict)
    artifacts: _typing.Dict[str, Any] = field(default_factory=dict)
    extra: _typing.Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> _typing.Dict[str, Any]:
        d = {
            "schema_version": self.schema_version,
            "generated_at": self.generated_at,
            "job_id": self.job_id,
            "subject_id": self.subject_id,
            "subject_name": self.subject_name,
            "architecture": self.architecture,
            "framework": self.framework,
            "num_params": self.num_params,
            "input_variables": self.input_variables,
            "output_variables": self.output_variables,
            "normalization": self.normalization,
            "training": self.training,
            "evaluation": self.evaluation,
            "physics": self.physics,
            "artifacts": self.artifacts,
        }
        if self.extra:
            d["extra"] = self.extra
        return d


def _metrics_to_dict(m: MetricResult) -> _typing.Dict[str, Any]:
    return regression_evaluation({
        "summary": {
            "r2": m.r2,
            "rmse": m.rmse,
            "mae": m.mae,
            "mape": m.mape,
            "max_error": m.max_error,
        },
        "per_variable": m.per_variable,
        "metric_validity": m.metric_validity,
    })


def _normalization_from_model(model) -> _typing.Dict[str, Any]:
    """从模型 buffer 提取归一化统计量（兼容 PINN 包装器）。"""
    src = model
    if not hasattr(src, "output_mean") and hasattr(src, "base_model"):
        src = src.base_model

    def _list(buf) -> _typing.Union[_typing.List[float], None]:
        if buf is None:
            return None
        return [float(v) for v in buf.detach().flatten().tolist()]

    return {
        "input_mean": _list(getattr(src, "input_mean", None)),
        "input_std": _list(getattr(src, "input_std", None)),
        "output_mean": _list(getattr(src, "output_mean", None)),
        "output_std": _list(getattr(src, "output_std", None)),
    }


class ModelReportGenerator:
    """
    生成模型卡片 JSON。

    用法：
        gen = ModelReportGenerator()
        card = gen.generate(
            model=model,
            metrics=test_metrics,
            training_result=result,
            job_id="job_42",
            subject_id="aero_performance",
            subject_name="高空台性能试验",
            architecture="LSTMBlackbox",
            input_variables=[...], output_variables=[...],
            hyperparams={"epochs": 100, "lr": 3e-4, ...},
            physics={...}, artifacts={"checkpoint": "..."},
        )
        gen.save(card, "reports/job_42_card.json")
    """

    def generate(
        self,
        *,
        model,
        metrics: MetricResult,
        training_result=None,
        job_id: str = "",
        subject_id: str = "",
        subject_name: str = "",
        architecture: str = "",
        framework: str = "pytorch",
        input_variables: _typing.Union[_typing.List[str], None] = None,
        output_variables: _typing.Union[_typing.List[str], None] = None,
        hyperparams: _typing.Union[_typing.Dict[str, Any], None] = None,
        physics: _typing.Union[_typing.Dict[str, Any], None] = None,
        artifacts: _typing.Union[_typing.Dict[str, Any], None] = None,
        extra: _typing.Union[_typing.Dict[str, Any], None] = None,
    ) -> ModelCard:
        num_params = sum(p.numel() for p in model.parameters())

        training_block: _typing.Dict[str, Any] = dict(hyperparams or {})
        if training_result is not None:
            training_block.update({
                "best_epoch": training_result.best_epoch,
                "best_val_loss": training_result.best_val_loss,
                "epochs_run": len(training_result.history),
                "stopped_early": (
                    len(training_result.history) > 0
                    and training_result.best_epoch < len(training_result.history)
                ),
            })

        return ModelCard(
            schema_version=SCHEMA_VERSION,
            generated_at=_utc_now(),
            job_id=job_id,
            subject_id=subject_id,
            subject_name=subject_name,
            architecture=architecture,
            framework=framework,
            num_params=num_params,
            input_variables=list(input_variables or []),
            output_variables=list(output_variables or []),
            normalization=_normalization_from_model(model),
            training=training_block,
            evaluation=_metrics_to_dict(metrics),
            physics=dict(physics or {}),
            artifacts=dict(artifacts or {}),
            extra=dict(extra or {}),
        )

    def save(self, card: ModelCard, path: _typing.Union[str, Path]) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(card.to_dict(), f, ensure_ascii=False, indent=2)
        return out
