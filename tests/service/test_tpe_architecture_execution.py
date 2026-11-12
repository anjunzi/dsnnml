"""Minimal real CNN architecture search and readonly numerical selection."""

import copy

import numpy as np
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cnn_architecture import validate_cnn_definition
from dsnnml.service.tpe_cnn_execution import execute_tpe_cnn_trials
from dsnnml.service.tpe_order_contract import prepare_tpe_order
from dsnnml.service.tpe_selection import inspect_tpe_selection
from scripts.generate_cnn_nd_samples import arrays
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_architecture_order import architecture_order


def compiled_architecture(tmp_path, dimension):
    order = architecture_order(tmp_path, dimension)
    params = order["recipe_snapshot"]["nodes"][0]["parameters"]
    params["epochs"] = 1
    path = tmp_path / "nd.npz"
    np.savez_compressed(path, **arrays(dimension))
    order["data_bindings"]["cnn.training_data"] = ArtifactRef.from_local_file(
        "nd", path, kind="dataset", format="npz", metadata={"contract_id": "grid-supervised-v1",
        "input_variables": params["input_variables"], "output_variables": params["output_variables"]}).to_dict()
    return {**prepare_tpe_order(order, tmp_path / "run", "run"), "order": order}


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_real_architecture_candidates_train_then_select_without_updates(tmp_path, monkeypatch, dimension):
    compiled = compiled_architecture(tmp_path, dimension)
    context, spec = compiled["context"], compiled["spec"]
    before = copy.deepcopy(spec)
    calls = []
    original = torch.optim.Adam.step

    def counted(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", counted)
    monkeypatch.setattr(torch.onnx, "export", lambda *a, **k: pytest.fail("trial search exported"))
    result = execute_tpe_cnn_trials(context, spec)
    assert len(calls) == 6  # Two definitions, one epoch, nine rows / batch four.
    state = result["journal"]["state"]
    receipts = state["receipts"]
    assert len(receipts) == 2 and state["epoch_budget"]["reserved"] == 2
    assert {r["record"]["parameters"]["component_definition"]["definition_sha256"] for r in receipts} == {
        d["definition_sha256"] for d in spec["space"]["component_definition"]}
    assert all(r["record"]["best_epoch"] == 1 for r in receipts)
    assert result["terminal"]["phase"] == "trials_completed" and not result["delivery_performed"]
    files = _files(tmp_path)
    _forbid_writes(monkeypatch)
    selected = inspect_tpe_selection(context, spec, expected_journal_sha256=result["journal"]["sha256"])
    assert selected["selected_receipt"] == min(receipts, key=lambda r: (r["record"]["best_val_loss"], r["record"]["trial"]))
    assert not selected["training_performed"] and not selected["delivery_authorized"]
    assert not selected["test_used_for_selection"]
    assert _files(tmp_path) == files and spec == before


def test_unselected_catalog_conflict_rejects_before_attempt(tmp_path, monkeypatch):
    compiled = compiled_architecture(tmp_path, 2)
    spec = compiled["spec"]
    definition = copy.deepcopy(spec["space"]["component_definition"][1])
    definition.pop("definition_sha256")
    definition["component_version"] = "1"
    # A one-choice space is valid by itself but conflicts with the base catalog.
    spec["space"]["component_definition"] = [validate_cnn_definition(definition, require_digest=False)]
    spec["max_trials"] = 1
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("invalid catalog trained"))
    with pytest.raises(ValueError, match="conflicting definitions"):
        execute_tpe_cnn_trials(compiled["context"], spec)
    assert not (tmp_path / "run/tpe").exists()
