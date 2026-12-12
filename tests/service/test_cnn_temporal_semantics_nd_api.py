"""Same approved read-only HTTP contract with real tiny Conv1d/Conv3d sources."""

import json

import pytest

from tests.service.test_cnn_temporal_nd_api import sample as sample
from tests.service.test_cnn_temporal_nd_api import trained_source as trained_source
from tests.service.test_cnn_temporal_semantics_api import (
    test_successful_run_semantics_are_scoped_and_do_not_change_files_or_public_state as test_successful_run_semantics_are_scoped_and_do_not_change_files_or_public_state,
)


@pytest.fixture
def validation(sample):
    return json.loads((sample / "temporal_validation.json").read_text(encoding="utf-8"))
