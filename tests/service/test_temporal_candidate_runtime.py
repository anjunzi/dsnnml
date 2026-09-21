import copy
import json

import numpy as np
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.domain.temporal_incremental import (
    resolved_temporal_candidate_parameters,
    validate_frozen_temporal_recipe,
)
from dsnnml.service.temporal_candidate_runtime import open_prepared_temporal_candidate
from tests.service.test_temporal_candidate_data import source
from tests.service.test_temporal_parent import parent_fixture
from tests.service.test_temporal_snapshot import valid_payload  # noqa: F401


def preparation(tmp_path, payload):
    parent, _, _, spec, graph = parent_fixture(tmp_path, payload)
    (parent / "order.json").write_text(json.dumps({"recipe_snapshot": graph}))
    folder = tmp_path / "data"
    folder.mkdir()
    ref, _ = source(folder)
    path = ref.local_path()
    with np.load(path) as archive:
        times, fields = archive["times"], archive["snapshots"] + np.float32(.2)
    np.savez(path, times=times, snapshots=fields)
    ref = ArtifactRef.from_local_file("new-data", path, kind="dataset", format="npz", metadata=ref.metadata)
    candidate = copy.deepcopy(graph)
    candidate["nodes"][1]["parameters"].update(epochs=2, incremental=spec)
    return parent, candidate, ref.to_dict(), graph


@pytest.mark.parametrize("assessment", [False, True])
def test_preparation_binds_recipe_and_data_without_writes_or_rng_changes(tmp_path, valid_payload, assessment):  # noqa: F811
    _, recipe, ref, _ = preparation(tmp_path, valid_payload)
    if assessment:
        recipe["nodes"][1]["parameters"]["incremental"]["assessment"] = {role: ref for role in ("retention_data", "adaptation_data")}
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    rng = torch.get_rng_state().clone()
    with open_prepared_temporal_candidate(tmp_path / "candidate", recipe, ref) as prepared:
        assert prepared.budget["epochs"] == 2
        assert prepared.dataset_fingerprint["training_sha256"] != prepared.parent_evidence["dataset_fingerprint"]["training_sha256"]
        assert prepared.lineage["auto_publish"] is False
        assert prepared.lineage["normalization_policy"] == "frozen_parent_pod_coefficient_normalization"
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("change", ["dropout", "hidden_dims", "rank", "axes", "stride", "split", "metadata", "id", "ports"])
def test_frozen_recipe_rejects_unapproved_changes(tmp_path, valid_payload, change):  # noqa: F811
    _, recipe, _, original = preparation(tmp_path, valid_payload)
    if change in {"dropout", "hidden_dims"}:
        recipe["nodes"][1]["parameters"][change] = .2 if change == "dropout" else [8]
    elif change == "rank":
        recipe["nodes"][0]["parameters"]["n_modes"] = 1
    elif change == "axes":
        recipe["metadata"]["temporal_data"]["point_ids"].reverse()
    elif change in {"stride", "split"}:
        recipe["metadata"]["temporal_data"]["stride" if change == "stride" else "train_fraction"] = 2 if change == "stride" else .6
    elif change == "metadata":
        recipe["metadata"]["extra"] = "changed"
    elif change == "id":
        recipe["graph_id"] = "other"
    else:
        recipe["nodes"][1]["input_ports"] = ["conditions"]
    with pytest.raises(ValueError):
        validate_frozen_temporal_recipe(ModelGraph.from_dict(original), ModelGraph.from_dict(recipe))


@pytest.mark.parametrize("problem", ["self", "order", "same_data", "parent_hash", "assessment", "budget"])
def test_preparation_rejects_ineligible_context(tmp_path, valid_payload, problem):  # noqa: F811
    parent, recipe, ref, _ = preparation(tmp_path, valid_payload)
    workspace = tmp_path / "candidate"
    if problem == "self":
        workspace = parent
    elif problem == "order":
        (parent / "order.json").write_text("{}")
    elif problem == "same_data":
        original_ref, _ = source(tmp_path)
        ref = original_ref.to_dict()
    elif problem == "parent_hash":
        recipe["nodes"][1]["parameters"]["incremental"]["checkpoint_sha256"] = "0" * 64
    elif problem == "assessment":
        recipe["nodes"][1]["parameters"]["incremental"]["assessment"] = {"retention_data": ref}
    else:
        recipe["nodes"][1]["parameters"]["epochs"] = 257
    with pytest.raises(ValueError):
        with open_prepared_temporal_candidate(workspace, recipe, ref):
            pytest.fail("invalid preparation yielded")


def test_budget_changes_are_the_only_mutable_recipe_fields(tmp_path, valid_payload):  # noqa: F811
    _, recipe, _, original = preparation(tmp_path, valid_payload)
    recipe["nodes"][1]["parameters"].update(epochs=3, batch_size=2, lr=.0002, seed=43)
    validate_frozen_temporal_recipe(ModelGraph.from_dict(original), ModelGraph.from_dict(recipe))
    budget, _ = resolved_temporal_candidate_parameters(ModelGraph.from_dict(recipe))
    assert budget == {"epochs": 3, "batch_size": 2, "lr": .0002, "seed": 43}
