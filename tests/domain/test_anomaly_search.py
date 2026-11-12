"""Pure parameter interface is independent of service execution context."""

import subprocess
import sys
from copy import deepcopy

from dsnnml.domain.anomaly_search import plan_anomaly_parameters
from dsnnml.service.anomaly_search_plan import plan_anomaly_search
from tests.service.test_anomaly_search_plan import context


def test_mapping_interface_matches_execution_adapter_without_mutation():
    value = context()
    original = deepcopy(value.parameters)
    assert plan_anomaly_parameters(value.parameters) == plan_anomaly_search(value)
    assert value.parameters == original


def test_planner_import_adds_no_training_model_or_service_modules():
    result = subprocess.run([sys.executable, "-c",
        "import dsnnml, sys; baseline=set(sys.modules); "
        "from dsnnml.domain.anomaly_search import plan_anomaly_parameters; "
        "assert not any(k.startswith(('dsnnml.service.', 'dsnnml.models.', 'dsnnml.training.')) "
        "for k in set(sys.modules)-baseline)"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
