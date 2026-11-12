"""Custom GNN and optional derived POD retain fixed scalar-field physics."""

import pytest
import torch

from tests.service import test_gnn_candidate_api as candidates
from tests.service.test_derived_field_cpu_chain import assert_native_identity
from tests.service.test_derived_field_cpu_chain import request as derived_request
from tests.service.test_gnn_designed_chain import request as custom_request


@pytest.mark.parametrize("derived", [False, True])
@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_custom_fixed_physics_parent_candidate_and_retrain(tmp_path, monkeypatch, derived, aggregator):
    monkeypatch.setattr(candidates, "request", derived_request if derived else custom_request)
    candidates.test_real_process_candidate_preflight_delivery_and_fresh_retrain(tmp_path, "cpu", aggregator, True)
    if derived:
        assert_native_identity(tmp_path)
    paths = list((tmp_path / "jobs").glob("*/gnn/gnn_field.pt"))
    assert len(paths) == 3
    for path in paths:
        payload = torch.load(path, weights_only=True)
        assert payload["physics"]["enabled"] and payload["physics_contract"]
        assert payload["config"]["component_definition"]["base_component"] == "GNNTopologyModel"
