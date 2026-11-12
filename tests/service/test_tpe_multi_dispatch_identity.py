"""Dispatcher source changes must invalidate vector recovery identity."""

import hashlib
from pathlib import Path

import pytest

from dsnnml.service.tpe_cnn_execution import tpe_search_identity
from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order, prepare_tpe_order
from tests.service.test_tpe_supervision import prepared
from tests.training.test_tpe_multi_objective_replay import specification


@pytest.mark.parametrize("multi", [False, True])
@pytest.mark.parametrize("name", ["tpe_multi_root_dispatch.py", "tpe_multi_delivery_dispatch.py", "tpe_multi_training_dispatch.py",
                                 "tpe_multi_lifecycle.py"])
def test_vector_dispatch_source_bytes_are_bound_without_changing_scalar_contract(tmp_path, monkeypatch, multi, name):
    order, request, root = prepared(tmp_path)
    if multi:
        order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = specification()["multi_objective"]
    compiled = (prepare_multi_tpe_order if multi else prepare_tpe_order)(order, root, request.runtime.run_id)
    args = compiled["context"], compiled["spec"], compiled["timeout_seconds"], compiled["max_reserved_epochs"]
    before, inputs = tpe_search_identity(*args)
    source = Path(__file__).resolve().parents[2] / "dsnnml/service" / name
    key = "service/" + name
    if multi:
        assert inputs["implementation"][key] == hashlib.sha256(source.read_bytes()).hexdigest()
    else:
        assert key not in inputs["implementation"]
    original = Path.read_bytes
    def changed(path):
        value = original(path)
        return value + b"\n# simulated dispatcher change\n" if path.resolve() == source else value
    monkeypatch.setattr(Path, "read_bytes", changed)
    after, _ = tpe_search_identity(*args)
    assert (after != before) is multi
