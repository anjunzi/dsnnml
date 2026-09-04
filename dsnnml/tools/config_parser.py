# dsnnml/tools/config_parser.py
"""
配置解析器。

职责：
  1. 加载 shared_defaults.yaml（常量和默认值）
  2. 加载科目配置 YAML
  3. ${key.subkey} 变量替换
  4. 默认值填充（科目配置里省略的字段）
  5. 字段校验（返回 ParseResult）
  6. 构建 TrainingConfig 数据类

不做：任何训练逻辑 / 文件系统副作用 / extends 继承
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────
# 数据类层次（TrainingConfig）
# ─────────────────────────────────────────────────────────────────

@dataclass
class VariableSpec:
    name: str
    unit: str
    dtype: str = "float32"


@dataclass
class IOSpec:
    variables: list[VariableSpec]


@dataclass
class ReaderConfig:
    tool: str
    source_path: str
    channels: int
    format: str = "parquet"
    missing_value_strategy: str = "interpolate"
    variable_mapping: dict[str, str] = field(default_factory=dict)


@dataclass
class QualityCheckerConfig:
    tool: str
    method: str = "IQR"
    threshold: float = 3.0
    missing_value_strategy: str = "interpolate"


@dataclass
class PhysicalValidatorConfig:
    tool: str
    boundary_file: str
    on_violation: Literal["warn", "drop", "raise"] = "warn"
    violation_tag_column: str = "_phys_violation"


@dataclass
class SteadyStateConfig:
    tool: str
    window_sec: float
    stability_threshold: float
    min_duration_sec: float
    reference_variables: list[str]


@dataclass
class WindowerConfig:
    tool: str
    seq_len: int
    step_ms: int
    stride: int = 1


@dataclass
class FeatureEngineerConfig:
    tool: str
    operations: list[dict]


@dataclass
class DatasetSplitterConfig:
    tool: str
    output_dir: str
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    split_strategy: str = "temporal"
    dvc_enabled: bool = True


@dataclass
class DistortionExtractorConfig:
    tool: str
    probe_layout: str
    output_variables: list[str]
    distortion_index_method: str = "ARP1420"


@dataclass
class DataPipelineConfig:
    reader: ReaderConfig
    quality_checker: QualityCheckerConfig
    windower: WindowerConfig
    dataset_splitter: DatasetSplitterConfig
    # 独立训练（configs/templates/）的数据未必有物理边界文件，故可选
    physical_validator: PhysicalValidatorConfig | None = None
    steady_state: SteadyStateConfig | None = None
    feature_engineer: FeatureEngineerConfig | None = None
    distortion_extractor: DistortionExtractorConfig | None = None


@dataclass
class RARConfig:
    warmup_steps: int = 1000
    refine_every: int = 500
    top_k: int = 100


@dataclass
class PINNTrainConfig:
    enabled: bool = False
    equations: list[str] = field(default_factory=list)
    lambda_pde: float = 0.1
    lambda_bc: float = 0.05
    lambda_ic: float = 0.01
    weight_strategy: str = "gradnorm"
    rar_enabled: bool = True
    rar_config: RARConfig = field(default_factory=RARConfig)


@dataclass
class PrimaryModelConfig:
    architecture: str
    input_spec: IOSpec
    output_spec: IOSpec
    config: dict


@dataclass
class AuxiliaryModelConfig:
    architecture: str
    input_spec: IOSpec
    output_spec: IOSpec
    config: dict
    integration: str = "gate"


@dataclass
class ModelConfig:
    # primary / auxiliary 至少声明其一（runner 据此分轨：仅 primary=主黑匣轨、
    # 仅 auxiliary=辅助代理轨、两者皆有=合并轨），_validate 兜底校验。
    primary: PrimaryModelConfig | None = None
    pinn: PINNTrainConfig | None = None
    auxiliary: AuxiliaryModelConfig | None = None


@dataclass
class EarlyStoppingConfig:
    patience: int = 10
    monitor: str = "val_loss"
    min_delta: float = 1e-5


@dataclass
class LRSchedulerConfig:
    type: str = "cosine"
    config: dict = field(default_factory=dict)


@dataclass
class MultiGPUConfig:
    enabled: bool = False
    backend: str = "ddp"
    num_gpus: int = 1


@dataclass
class EWCConfig:
    enabled: bool = False
    lambda_ewc: float = 0.4
    base_model_path: str = ""


@dataclass
class TrainingRunConfig:
    executor: str
    epochs: int
    lr: float
    batch_size: int
    checkpoint_dir: str
    early_stopping: EarlyStoppingConfig = field(default_factory=EarlyStoppingConfig)
    lr_scheduler: LRSchedulerConfig = field(default_factory=LRSchedulerConfig)
    multi_gpu: MultiGPUConfig = field(default_factory=MultiGPUConfig)
    ewc: EWCConfig = field(default_factory=EWCConfig)
    optimizer: str = "adamw"


@dataclass
class PhysicalResidualConfig:
    enabled: bool = False
    threshold: float = 1e-3


@dataclass
class ConservationCheckConfig:
    interface: str = "IF-01"
    tolerance: float = 0.001


@dataclass
class GeneralizationConfig:
    enabled: bool = False
    out_of_range_ratio: float = 0.05


@dataclass
class ONNXConsistencyConfig:
    enabled: bool = True
    max_diff_threshold: float = 1e-5


@dataclass
class DistortionAccuracyConfig:
    enabled: bool = False
    target_variable: str = "DPCP"
    threshold: float = 0.02


@dataclass
class EvaluationConfig:
    metrics: list[str] = field(
        default_factory=lambda: ["R2", "RMSE", "MAPE", "MaxError"]
    )
    physical_residual: PhysicalResidualConfig | None = None
    conservation_check: ConservationCheckConfig | None = None
    generalization: GeneralizationConfig | None = None
    onnx_consistency: ONNXConsistencyConfig = field(default_factory=ONNXConsistencyConfig)
    distortion_accuracy: DistortionAccuracyConfig | None = None


@dataclass
class ONNXExportConfig:
    output_path: str
    opset: int = 18
    optimize: bool = True
    custom_ops: list[str] = field(default_factory=list)


@dataclass
class FMUExportConfig:
    enabled: bool = False
    step_ms: int = 1
    variables_file: str = ""
    output_path: str = ""
    platforms: list[str] = field(default_factory=lambda: ["x86_nvidia"])


@dataclass
class ExportConfig:
    onnx: ONNXExportConfig
    fmu: FMUExportConfig | None = None


@dataclass
class TrainingConfig:
    subject_id: str
    subject_name: str
    data_pipeline: DataPipelineConfig
    model: ModelConfig
    training: TrainingRunConfig
    evaluation: EvaluationConfig
    export: ExportConfig
    job_id: str = ""


def training_config_snapshot(config: TrainingConfig) -> dict[str, Any]:
    """Return a JSON-safe training snapshot without absent optional sections."""

    def remove_none(value):
        if isinstance(value, dict):
            return {
                key: remove_none(item)
                for key, item in value.items()
                if item is not None
            }
        if isinstance(value, list):
            return [remove_none(item) for item in value]
        return value

    return remove_none(asdict(config))


# ─────────────────────────────────────────────────────────────────
# 解析结果
# ─────────────────────────────────────────────────────────────────

@dataclass
class ValidationError:
    field: str
    message: str

    def __str__(self) -> str:
        return f"[{self.field}] {self.message}"


@dataclass
class ParseResult:
    config: TrainingConfig | None
    errors: list[ValidationError]
    warnings: list[str]

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0


# ─────────────────────────────────────────────────────────────────
# ConfigParser
# ─────────────────────────────────────────────────────────────────

class ConfigParser:
    """
    加载和验证 DSNNML 配置文件。

    用法：
        parser = ConfigParser("configs/shared_defaults.yaml")
        result = parser.parse("configs/subjects/aero_performance.yaml")
        if not result.is_valid:
            for e in result.errors:
                print(e)
        else:
            cfg = result.config
    """

    def __init__(self, shared_defaults_path: str | Path):
        self._defaults = self._load_yaml(Path(shared_defaults_path))
        logger.info(f"Loaded shared_defaults from: {shared_defaults_path}")

    def parse(self, subject_config_path: str | Path) -> ParseResult:
        raw = self._load_yaml(Path(subject_config_path))
        substituted = self._substitute_variables(raw)
        merged = self._merge_defaults(substituted)
        errors, warnings = self._validate(merged)
        if errors:
            return ParseResult(config=None, errors=errors, warnings=warnings)
        try:
            config = self._build_config(merged)
        except Exception as e:
            errors.append(ValidationError("_build", str(e)))
            return ParseResult(config=None, errors=errors, warnings=warnings)
        return ParseResult(config=config, errors=[], warnings=warnings)

    # ── YAML 加载 ────────────────────────────────────────────────

    def _load_yaml(self, path: Path) -> dict:
        with path.open("r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    # ── 变量替换：${key.subkey} → value ─────────────────────────

    def _substitute_variables(self, raw: dict) -> dict:
        """递归替换所有字符串值中的 ${key.subkey} 占位符"""
        flat = self._flatten(self._defaults)

        def replace(obj: Any) -> Any:
            if isinstance(obj, str):
                def sub(m: re.Match) -> str:
                    key = m.group(1)
                    if key in flat:
                        return str(flat[key])
                    logger.warning(f"变量 ${{{key}}} 未在 shared_defaults 中定义")
                    return m.group(0)
                return re.sub(r"\$\{([^}]+)\}", sub, obj)
            elif isinstance(obj, dict):
                return {k: replace(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [replace(item) for item in obj]
            return obj

        return replace(raw)

    def _flatten(self, d: dict, prefix: str = "") -> dict[str, Any]:
        """将嵌套 dict 展平为 "a.b.c" 形式的键"""
        result: dict[str, Any] = {}
        for k, v in d.items():
            full_key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                result.update(self._flatten(v, full_key))
            else:
                result[full_key] = v
        return result

    # ── 默认值填充 ───────────────────────────────────────────────

    def _merge_defaults(self, raw: dict) -> dict:
        """将 shared_defaults.defaults 填充到科目配置的空缺字段"""
        defaults = self._defaults.get("defaults", {})
        result = dict(raw)

        dp = result.get("data_pipeline", {})
        for section in ("reader", "quality_checker", "windower", "dataset_splitter"):
            if section in dp and section in defaults:
                merged_section = {**defaults[section], **dp[section]}
                dp[section] = merged_section
        result["data_pipeline"] = dp

        training = result.get("training", {})
        for key in ("optimizer", "lr_scheduler", "multi_gpu", "early_stopping"):
            if key not in training and key in defaults.get("training", {}):
                training[key] = defaults["training"][key]
        result["training"] = training

        if "pinn" in result.get("model", {}):
            pinn_defaults = defaults.get("pinn", {})
            result["model"]["pinn"] = {
                **pinn_defaults, **result["model"]["pinn"]
            }

        return result

    # ── 字段校验 ─────────────────────────────────────────────────

    def _validate(self, merged: dict) -> tuple[list[ValidationError], list[str]]:
        errors: list[ValidationError] = []
        warnings: list[str] = []

        # 必填字段
        for field_name in (
            "subject_id",
            "subject_name",
            "data_pipeline",
            "model",
            "training",
            "evaluation",
            "export",
        ):
            if field_name not in merged:
                errors.append(ValidationError(field_name, "缺少必填字段"))

        if errors:
            return errors, warnings

        # 旧 YAML 兼容配置仍要求 primary / auxiliary 至少其一。
        model_section = merged.get("model", {})
        if "primary" not in model_section and "auxiliary" not in model_section:
            errors.append(ValidationError(
                "model", "必须声明 model.primary 或 model.auxiliary 至少其一"
            ))
            return errors, warnings

        # seq_len 一致性
        windower_seq = merged.get("data_pipeline", {}).get("windower", {}).get("seq_len")
        model_seq = (
            merged.get("model", {})
            .get("primary", {})
            .get("config", {})
            .get("seq_len")
        )
        if windower_seq and model_seq and windower_seq != model_seq:
            errors.append(ValidationError(
                "seq_len",
                f"windower.seq_len={windower_seq} 与 model.primary.config.seq_len={model_seq} 不一致",
            ))

        # 数据集划分比例
        splitter = merged.get("data_pipeline", {}).get("dataset_splitter", {})
        tr = splitter.get("train_ratio", 0)
        vl = splitter.get("val_ratio", 0)
        ts = splitter.get("test_ratio", 0)
        if abs(tr + vl + ts - 1.0) > 0.01:
            errors.append(ValidationError(
                "dataset_splitter",
                f"train+val+test={tr+vl+ts:.3f} ≠ 1.0",
            ))

        # FMU 步长
        fmu = merged.get("export", {}).get("fmu", {})
        if fmu.get("enabled") and fmu.get("step_ms", 0) <= 0:
            errors.append(ValidationError("fmu.step_ms", "必须 > 0"))

        # 进气畸变 auxiliary（GNNTopologyModel）：Phase 3 决定采用「固定拓扑 + matmul 化」
        # 的 ONNX 原生实现（GraphSAGE 邻域聚合 = 稠密 matmul），不依赖任何自定义算子，
        # 故不再强制 custom_ops 含 GNNMessagePassingOp。若仍声明该算子，仅告警提示其多余。
        if merged.get("model", {}).get("auxiliary"):
            custom_ops = merged.get("export", {}).get("onnx", {}).get("custom_ops", [])
            if "GNNMessagePassingOp" in custom_ops:
                warnings.append(
                    "custom_ops 含 GNNMessagePassingOp，但 matmul 化 GNNTopologyModel "
                    "无需自定义算子，可移除"
                )

        # PINN 方程非空检查
        pinn = merged.get("model", {}).get("pinn", {})
        if pinn.get("enabled") and not pinn.get("equations"):
            errors.append(ValidationError(
                "model.pinn.equations", "pinn.enabled=true 时 equations 不能为空"
            ))

        # 时序数据切分策略建议
        if splitter.get("split_strategy") == "random":
            warnings.append(
                "split_strategy=random 不推荐用于时序数据，建议使用 'temporal'"
            )

        return errors, warnings

    # ── 构建 TrainingConfig ──────────────────────────────────────

    @staticmethod
    def _build_config(merged: dict) -> TrainingConfig:
        dp = merged["data_pipeline"]
        m = merged["model"]
        tr = merged["training"]
        ev = merged["evaluation"]
        ex = merged["export"]

        def io_spec(spec_dict: dict) -> IOSpec:
            return IOSpec(
                variables=[
                    VariableSpec(v if isinstance(v, str) else v["name"],
                                 "" if isinstance(v, str) else v.get("unit", ""),
                                 "float32" if isinstance(v, str) else v.get("dtype", "float32"))
                    for v in spec_dict.get("variables", [])
                ]
            )

        primary: PrimaryModelConfig | None = None
        if "primary" in m:
            primary_raw = m["primary"]
            primary = PrimaryModelConfig(
                architecture=primary_raw["architecture"],
                input_spec=io_spec(primary_raw.get("input_spec", {})),
                output_spec=io_spec(primary_raw.get("output_spec", {})),
                config=primary_raw.get("config", {}),
            )

        auxiliary: AuxiliaryModelConfig | None = None
        if "auxiliary" in m:
            aux_raw = m["auxiliary"]
            auxiliary = AuxiliaryModelConfig(
                architecture=aux_raw["architecture"],
                input_spec=io_spec(aux_raw.get("input_spec", {})),
                output_spec=io_spec(aux_raw.get("output_spec", {})),
                config=aux_raw.get("config", {}),
                integration=aux_raw.get("integration", "gate"),
            )

        pinn_cfg: PINNTrainConfig | None = None
        if "pinn" in m:
            p = m["pinn"]
            rar_raw = p.get("rar_config", {})
            pinn_cfg = PINNTrainConfig(
                enabled=p.get("enabled", False),
                equations=p.get("equations", []),
                lambda_pde=p.get("lambda_pde", 0.1),
                lambda_bc=p.get("lambda_bc", 0.05),
                lambda_ic=p.get("lambda_ic", 0.01),
                weight_strategy=p.get("weight_strategy", "gradnorm"),
                rar_enabled=p.get("rar_enabled", True),
                rar_config=RARConfig(**rar_raw) if rar_raw else RARConfig(),
            )

        early = tr.get("early_stopping", {})
        lr_sched = tr.get("lr_scheduler", {})
        multi_gpu = tr.get("multi_gpu", {})
        ewc = tr.get("ewc", {})

        onnx_raw = ex["onnx"]
        fmu_raw = ex.get("fmu")

        return TrainingConfig(
            subject_id=merged["subject_id"],
            subject_name=merged["subject_name"],
            job_id=merged.get("job_id", ""),
            data_pipeline=DataPipelineConfig(
                reader=ReaderConfig(**{k: v for k, v in dp["reader"].items()
                                       if k != "tool"},
                                    tool=dp["reader"]["tool"]),
                quality_checker=QualityCheckerConfig(
                    **{k: v for k, v in dp["quality_checker"].items()}
                ),
                physical_validator=(
                    PhysicalValidatorConfig(**dp["physical_validator"])
                    if "physical_validator" in dp else None
                ),
                windower=WindowerConfig(**dp["windower"]),
                dataset_splitter=DatasetSplitterConfig(**dp["dataset_splitter"]),
                steady_state=(
                    SteadyStateConfig(**dp["steady_state"])
                    if "steady_state" in dp else None
                ),
                feature_engineer=(
                    FeatureEngineerConfig(**dp["feature_engineer"])
                    if "feature_engineer" in dp else None
                ),
                distortion_extractor=(
                    DistortionExtractorConfig(**dp["distortion_extractor"])
                    if "distortion_extractor" in dp else None
                ),
            ),
            model=ModelConfig(primary=primary, pinn=pinn_cfg, auxiliary=auxiliary),
            training=TrainingRunConfig(
                executor=tr["executor"],
                epochs=tr["epochs"],
                lr=tr["lr"],
                batch_size=tr["batch_size"],
                checkpoint_dir=tr["checkpoint_dir"],
                optimizer=tr.get("optimizer", "adamw"),
                early_stopping=EarlyStoppingConfig(**early) if early else EarlyStoppingConfig(),
                lr_scheduler=LRSchedulerConfig(**lr_sched) if lr_sched else LRSchedulerConfig(),
                multi_gpu=MultiGPUConfig(**multi_gpu) if multi_gpu else MultiGPUConfig(),
                ewc=EWCConfig(**ewc) if ewc else EWCConfig(),
            ),
            evaluation=EvaluationConfig(
                metrics=ev.get("metrics", ["R2", "RMSE", "MAPE", "MaxError"]),
                physical_residual=(
                    PhysicalResidualConfig(**ev["physical_residual"])
                    if "physical_residual" in ev else None
                ),
                conservation_check=(
                    ConservationCheckConfig(**ev["conservation_check"])
                    if "conservation_check" in ev else None
                ),
                generalization=(
                    GeneralizationConfig(**ev["generalization"])
                    if "generalization" in ev else None
                ),
                onnx_consistency=ONNXConsistencyConfig(
                    **ev.get("onnx_consistency", {})
                ),
                distortion_accuracy=(
                    DistortionAccuracyConfig(**ev["distortion_accuracy"])
                    if "distortion_accuracy" in ev else None
                ),
            ),
            export=ExportConfig(
                onnx=ONNXExportConfig(**onnx_raw),
                fmu=FMUExportConfig(**fmu_raw) if fmu_raw else None,
            ),
        )


def training_config_from_snapshot(snapshot: dict[str, Any]) -> TrainingConfig:
    """Rebuild a typed config from :func:`training_config_snapshot` output."""
    if not isinstance(snapshot, dict):
        raise TypeError("training config snapshot must be an object")
    return ConfigParser._build_config(snapshot)
