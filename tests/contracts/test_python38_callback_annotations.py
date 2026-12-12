"""SDK callback and dataset signatures remain inspectable on Python 3.8."""

from typing import Callable, Iterator, Mapping, Optional, get_type_hints

import pytest

from dsnnml.service.deployment_preflight import DeploymentPreflightReport
from dsnnml.service.node_execution_backend import NodeProcessExecutionBackend
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionContext,
    NodeExecutionResult,
    NodeRunnerRegistry,
)
from dsnnml.service.s3_dataset_materializer import S3DatasetMaterializer
from dsnnml.training.anomaly_data import AnomalyDataset, open_anomaly_dataset
from dsnnml.training.cnn_data import CnnDataset, open_cnn_dataset


@pytest.mark.parametrize(
    ("target", "field", "expected"),
    [
        (CnnDataset.training_statistics, "cancellation_check", Optional[Callable[[], None]]),
        (open_cnn_dataset, "return", Iterator[CnnDataset]),
        (AnomalyDataset.training_statistics, "cancellation_check", Optional[Callable[[], None]]),
        (open_anomaly_dataset, "return", Iterator[AnomalyDataset]),
        (FunctionNodeRunner, "handler", Callable[[NodeExecutionContext], NodeExecutionResult]),
        (NodeProcessExecutionBackend.__init__, "registry_factory", Callable[[str], NodeRunnerRegistry]),
        (S3DatasetMaterializer.materialize, "cancel_check", Optional[Callable[[], None]]),
        (DeploymentPreflightReport, "host", Mapping[str, str]),
    ],
)
def test_sdk_signature_can_be_resolved_on_supported_python(target, field, expected):
    assert get_type_hints(target)[field] == expected
