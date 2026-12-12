"""Internal typed training snapshots; no YAML loading or configuration merging."""

from __future__ import annotations

import typing as _typing
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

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
    variables: _typing.List[VariableSpec]


@dataclass
class ReaderConfig:
    tool: str
    source_path: str
    channels: int
    format: str = "parquet"
    missing_value_strategy: str = "interpolate"
    variable_mapping: _typing.Dict[str, str] = field(default_factory=dict)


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
    reference_variables: _typing.List[str]


@dataclass
class WindowerConfig:
    tool: str
    seq_len: int
    step_ms: int
    stride: int = 1


@dataclass
class FeatureEngineerConfig:
    tool: str
    operations: _typing.List[dict]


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
    output_variables: _typing.List[str]
    distortion_index_method: str = "ARP1420"


@dataclass
class DataPipelineConfig:
    reader: ReaderConfig
    quality_checker: QualityCheckerConfig
    windower: WindowerConfig
    dataset_splitter: DatasetSplitterConfig
    # 独立训练（configs/templates/）的数据未必有物理边界文件，故可选
    physical_validator: _typing.Union[PhysicalValidatorConfig, None] = None
    steady_state: _typing.Union[SteadyStateConfig, None] = None
    feature_engineer: _typing.Union[FeatureEngineerConfig, None] = None
    distortion_extractor: _typing.Union[DistortionExtractorConfig, None] = None


@dataclass
class RARConfig:
    warmup_steps: int = 1000
    refine_every: int = 500
    top_k: int = 100


@dataclass
class PINNTrainConfig:
    enabled: bool = False
    equations: _typing.List[str] = field(default_factory=list)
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
    primary: _typing.Union[PrimaryModelConfig, None] = None
    pinn: _typing.Union[PINNTrainConfig, None] = None
    auxiliary: _typing.Union[AuxiliaryModelConfig, None] = None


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
    metrics: _typing.List[str] = field(default_factory=lambda: ["R2", "RMSE", "MAPE", "MaxError"])
    physical_residual: _typing.Union[PhysicalResidualConfig, None] = None
    conservation_check: _typing.Union[ConservationCheckConfig, None] = None
    generalization: _typing.Union[GeneralizationConfig, None] = None
    onnx_consistency: ONNXConsistencyConfig = field(default_factory=ONNXConsistencyConfig)
    distortion_accuracy: _typing.Union[DistortionAccuracyConfig, None] = None


@dataclass
class ONNXExportConfig:
    output_path: str
    opset: int = 18
    optimize: bool = True
    custom_ops: _typing.List[str] = field(default_factory=list)


@dataclass
class FMUExportConfig:
    enabled: bool = False
    step_ms: int = 1
    variables_file: str = ""
    output_path: str = ""
    platforms: _typing.List[str] = field(default_factory=lambda: ["x86_nvidia"])


@dataclass
class ExportConfig:
    onnx: ONNXExportConfig
    fmu: _typing.Union[FMUExportConfig, None] = None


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


def training_config_snapshot(config: TrainingConfig) -> _typing.Dict[str, Any]:
    """Return a JSON-safe training snapshot without absent optional sections."""

    def remove_none(value):
        if isinstance(value, dict):
            return {key: remove_none(item) for key, item in value.items() if item is not None}
        if isinstance(value, list):
            return [remove_none(item) for item in value]
        return value

    return remove_none(asdict(config))


def _build_config(merged: dict) -> TrainingConfig:
    dp = merged["data_pipeline"]
    m = merged["model"]
    tr = merged["training"]
    ev = merged["evaluation"]
    ex = merged["export"]

    def io_spec(spec_dict: dict) -> IOSpec:
        return IOSpec(
            variables=[
                VariableSpec(
                    v if isinstance(v, str) else v["name"],
                    "" if isinstance(v, str) else v.get("unit", ""),
                    "float32" if isinstance(v, str) else v.get("dtype", "float32"),
                )
                for v in spec_dict.get("variables", [])
            ]
        )

    primary: _typing.Union[PrimaryModelConfig, None] = None
    if "primary" in m:
        primary_raw = m["primary"]
        primary = PrimaryModelConfig(
            architecture=primary_raw["architecture"],
            input_spec=io_spec(primary_raw.get("input_spec", {})),
            output_spec=io_spec(primary_raw.get("output_spec", {})),
            config=primary_raw.get("config", {}),
        )

    auxiliary: _typing.Union[AuxiliaryModelConfig, None] = None
    if "auxiliary" in m:
        aux_raw = m["auxiliary"]
        auxiliary = AuxiliaryModelConfig(
            architecture=aux_raw["architecture"],
            input_spec=io_spec(aux_raw.get("input_spec", {})),
            output_spec=io_spec(aux_raw.get("output_spec", {})),
            config=aux_raw.get("config", {}),
            integration=aux_raw.get("integration", "gate"),
        )

    pinn_cfg: _typing.Union[PINNTrainConfig, None] = None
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
            reader=ReaderConfig(
                **{k: v for k, v in dp["reader"].items() if k != "tool"}, tool=dp["reader"]["tool"]
            ),
            quality_checker=QualityCheckerConfig(
                **{k: v for k, v in dp["quality_checker"].items()}
            ),
            physical_validator=(
                PhysicalValidatorConfig(**dp["physical_validator"])
                if "physical_validator" in dp
                else None
            ),
            windower=WindowerConfig(**dp["windower"]),
            dataset_splitter=DatasetSplitterConfig(**dp["dataset_splitter"]),
            steady_state=(
                SteadyStateConfig(**dp["steady_state"]) if "steady_state" in dp else None
            ),
            feature_engineer=(
                FeatureEngineerConfig(**dp["feature_engineer"])
                if "feature_engineer" in dp
                else None
            ),
            distortion_extractor=(
                DistortionExtractorConfig(**dp["distortion_extractor"])
                if "distortion_extractor" in dp
                else None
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
                if "physical_residual" in ev
                else None
            ),
            conservation_check=(
                ConservationCheckConfig(**ev["conservation_check"])
                if "conservation_check" in ev
                else None
            ),
            generalization=(
                GeneralizationConfig(**ev["generalization"]) if "generalization" in ev else None
            ),
            onnx_consistency=ONNXConsistencyConfig(**ev.get("onnx_consistency", {})),
            distortion_accuracy=(
                DistortionAccuracyConfig(**ev["distortion_accuracy"])
                if "distortion_accuracy" in ev
                else None
            ),
        ),
        export=ExportConfig(
            onnx=ONNXExportConfig(**onnx_raw),
            fmu=FMUExportConfig(**fmu_raw) if fmu_raw else None,
        ),
    )


def training_config_from_snapshot(snapshot: _typing.Dict[str, Any]) -> TrainingConfig:
    """Rebuild a typed config from :func:`training_config_snapshot` output."""
    if not isinstance(snapshot, dict):
        raise TypeError("training config snapshot must be an object")
    return _build_config(snapshot)
