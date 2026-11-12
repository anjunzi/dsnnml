"""Designed fixed physics preserves ordinary full-batch updates on retry."""

import pytest

from dsnnml.domain.gnn_architecture import validate_gnn_definition
from tests.service import test_gnn_epoch_exact_api as ordinary
from tests.service.test_derived_field_cpu_chain import assert_native_identity
from tests.service.test_derived_field_cpu_chain import request as derived_request
from tests.service.test_gnn_designed_chain import request as custom_request


@pytest.mark.parametrize("derived", [False, True])
@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_ordinary_physics_epoch_matches_continuous(tmp_path, monkeypatch, derived, aggregator):
    factory = derived_request if derived else custom_request

    def request(root, **kwargs):
        body = factory(root, **dict(kwargs, pinn=True))
        node = next(n for n in body["recipe_snapshot"]["nodes"] if n["component"] == "GNNTopologyModel")
        definition = node["parameters"]["component_definition"]
        definition.pop("definition_sha256")
        definition["architecture"]["dropout"] = .2
        node["parameters"]["component_definition"] = validate_gnn_definition(definition, require_digest=False)
        return body

    monkeypatch.setattr(ordinary, "designed_request", request)
    ordinary.test_complete_epoch_dropout_matches_continuous_training(tmp_path, monkeypatch, aggregator)
    if derived:
        assert_native_identity(tmp_path)
