"""Preserve fixed control during fresh copying; invalid control cannot disappear."""

import copy

import pytest

from dsnnml.service.cnn_control_order import plan_order_control
from dsnnml.service.retraining import build_retraining_request
from dsnnml.service.schemas import RetrainRequest
from tests.service.test_cnn_control_order import order_fixture
from tests.service.test_retraining import source_client as source_client


def test_fresh_copy_preserves_fixed_control_without_parent_run_state(tmp_path):
    order = order_fixture(tmp_path)
    order["name"] = "controlled source"
    before = copy.deepcopy(order)
    request, provenance = build_retraining_request({"job_id": "source", "device": "cpu"}, order, RetrainRequest())
    assert request.training_control.model_dump() == order["training_control"]
    assert request.order_id is None and request.initialization_policy == "fresh"
    assert provenance["kind"] == "configuration_only"
    fresh = request.model_dump(mode="json", exclude_none=True)
    fresh["order_id"] = "new-order"
    assert plan_order_control(fresh, device="cpu").plan != plan_order_control(order, device="cpu").plan
    assert order == before
    request.training_control.budget_seconds = 15
    assert order == before
    replacement = copy.deepcopy(order["training_control"])
    replacement["budget_seconds"] = 20
    changed, _ = build_retraining_request({"job_id": "source", "device": "cpu"}, order,
        RetrainRequest(training_control=replacement))
    assert changed.training_control.budget_seconds == 20
    assert order == before


def test_replacement_cannot_reuse_incompatible_policy_reference(tmp_path):
    order = order_fixture(tmp_path)
    order["name"] = "controlled source"
    recipe = copy.deepcopy(order["recipe_snapshot"])
    recipe["nodes"][0]["parameters"]["epochs"] += 1
    request, _ = build_retraining_request({"job_id": "source", "device": "cpu"}, order,
        RetrainRequest(recipe_snapshot=recipe))
    fresh = request.model_dump(mode="json", exclude_none=True)
    fresh["order_id"] = "new-order"
    with pytest.raises(ValueError, match="policy_target_mismatch"):
        plan_order_control(fresh, device="cpu")
    with pytest.raises(ValueError, match="training_control"):
        RetrainRequest(training_control=None)


@pytest.mark.parametrize("control", [None, {}, {"qualified": True}])
@pytest.mark.parametrize("replace_recipe", [False, True])
def test_control_source_is_not_silently_downgraded(source_client, control, replace_recipe):
    _, manager, source = source_client
    order = manager.require_order_snapshot(source)
    order["training_control"] = control
    before = copy.deepcopy(order)
    body = RetrainRequest(recipe_snapshot=order["recipe_snapshot"]) if replace_recipe else RetrainRequest()
    with pytest.raises(ValueError, match="training_control"):
        build_retraining_request(manager.get(source), order, body)
    assert order == before


@pytest.mark.parametrize("replace_recipe", [False, True])
def test_http_rejection_creates_no_order_or_run(source_client, monkeypatch, replace_recipe):
    client, manager, source = source_client
    order = manager.require_order_snapshot(source)
    order["training_control"] = {"node_id": order["recipe_snapshot"]["nodes"][0]["node_id"]}
    monkeypatch.setattr(manager, "require_order_snapshot", lambda _: copy.deepcopy(order))
    jobs = client.get("/jobs").json()
    orders = client.get("/production-orders").json()
    def forbidden(*args, **kwargs):
        pytest.fail("controlled source must be rejected before submission")
    monkeypatch.setattr(manager, "submit_production_order", forbidden)
    body = {"recipe_snapshot": order["recipe_snapshot"]} if replace_recipe else {}
    response = client.post(f"/jobs/{source}/retrain", json=body)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "RETRAIN_CONFIGURATION_INVALID"
    assert client.get("/jobs").json() == jobs
    assert client.get("/production-orders").json() == orders
