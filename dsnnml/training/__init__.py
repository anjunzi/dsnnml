# dsnnml/training/__init__.py
"""训练层：数据、指标、训练循环。"""

from dsnnml.training.builder import (
    build_constraints,
    build_model,
    build_parquet_config,
    build_trainer_config,
)
from dsnnml.training.data import (
    INPUT_VARIABLES,
    OUTPUT_VARIABLES,
    MockDataConfig,
    TransientDataConfig,
    make_mock_dataset,
    make_mock_loaders,
    make_transient_dataset,
    make_transient_loaders,
)
from dsnnml.training.logger import TrainingLogger
from dsnnml.training.metrics import MetricResult, compute_metrics
from dsnnml.training.parquet_data import (
    ParquetDataConfig,
    make_parquet_dataset,
    make_parquet_loaders,
)
from dsnnml.training.report import ModelCard, ModelReportGenerator
from dsnnml.training.trainer import Trainer, TrainerConfig, TrainingResult

__all__ = [
    "MockDataConfig",
    "make_mock_dataset",
    "make_mock_loaders",
    "TransientDataConfig",
    "make_transient_dataset",
    "make_transient_loaders",
    "ParquetDataConfig",
    "make_parquet_dataset",
    "make_parquet_loaders",
    "INPUT_VARIABLES",
    "OUTPUT_VARIABLES",
    "MetricResult",
    "compute_metrics",
    "Trainer",
    "TrainerConfig",
    "TrainingResult",
    "TrainingLogger",
    "ModelCard",
    "ModelReportGenerator",
    "build_model",
    "build_constraints",
    "build_trainer_config",
    "build_parquet_config",
]
