"""Pinned physics parents require exact recipe and saved operator evidence."""

import copy
import hashlib
import json

import pytest
import torch

from dsnnml.domain.gnn_incremental import field_candidate_nodes, field_candidate_physics
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.models.gnn_topology import GNNTopologyConfig, GNNTopologyModel
from dsnnml.service.gnn_candidate_runtime import open_prepared_gnn_candidate
from dsnnml.service.gnn_incremental import load_gnn_parent
from dsnnml.training.fixed_field_physics import FixedFieldPhysics
from tests.service.test_gnn_candidate_runtime import prepared


def physics_parent(tmp_path, aggregator="sage"):
    values = prepared(tmp_path, aggregator)
    parent, recipe, ref, payload, native, manifest_path, manifest = values
    node = {"node_id": "physics", "component": "PINNConstraint", "kind": "physics_constraint",
            "parameters": {"target_node": "network", "equations": ["mass_conservation", "momentum_conservation"],
                           "lambda_pde": .2, "weight_strategy": "fixed"}}
    recipe["nodes"].append(copy.deepcopy(node))
    order = json.loads((parent / "order.json").read_text())
    order["recipe_snapshot"]["nodes"].append(copy.deepcopy(node))
    (parent / "order.json").write_text(json.dumps(order))
    payload["physics"] = field_candidate_physics(ModelGraph.from_dict(recipe))
    config = payload["config"]
    payload["physics_contract"] = FixedFieldPhysics(
        payload["physics"], **{key: config[key] for key in ("n_rings", "n_sectors", "n_vars")}).manifest
    repin(values)
    return values


def repin(values):
    _, recipe, _, payload, native, manifest_path, manifest = values
    torch.save(payload, native)
    record = manifest["artifact_integrity"]["native_snapshot"]
    record["size_bytes"] = native.stat().st_size
    spec = recipe["nodes"][1]["parameters"]["incremental"]
    spec["checkpoint_sha256"] = record["sha256"] = hashlib.sha256(native.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))


@pytest.mark.parametrize("aggregator,device", [("sage", "cpu"), ("gat", "cpu"), ("sage", "cuda:0"), ("gat", "cuda:0")])
def test_internal_preparation_and_weight_installation_require_explicit_frozen_physics(tmp_path, aggregator, device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    values = physics_parent(tmp_path, aggregator)
    _, recipe, ref, payload, *_ = values
    model = GNNTopologyModel(GNNTopologyConfig(**payload["config"])).to(device)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    rng = torch.get_rng_state().clone()
    with open_prepared_gnn_candidate(tmp_path / "child", recipe, ref) as (parameters, _, parent, identity):
        assert parent["physics_contract"] == payload["physics_contract"]
        spec = parameters["incremental"]
        with pytest.raises(ValueError):
            load_gnn_parent(tmp_path / "child", spec, model, identity)  # No inference from parent name.
        pod, lineage = load_gnn_parent(tmp_path / "child", spec, model, identity,
                                       physics=field_candidate_physics(ModelGraph.from_dict(recipe)))
        assert lineage["physics_contract"] == payload["physics_contract"]
        assert all(torch.equal(value.cpu(), payload["state_dict"][key]) for key, value in model.state_dict().items())
        assert torch.equal(pod["state_dict"]["basis"], payload["pod"]["state_dict"]["basis"])
    assert torch.equal(rng, torch.get_rng_state())
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    # Public graph admission has not been opened by the internal opt-in.
    with pytest.raises(ValueError):
        field_candidate_nodes(ModelGraph.from_dict(recipe))


@pytest.mark.parametrize("problem", ["missing_evidence", "operator", "weight", "equations", "recipe_weight", "recipe_rules",
                                    "rule_removed", "zero", "unknown", "duplicate", "strategy", "extra", "trainable", "port"])
def test_invalid_physics_parent_never_yields_or_mutates(tmp_path, problem):
    values = physics_parent(tmp_path)
    _, recipe, ref, payload, *_ = values
    constraint = recipe["nodes"][-1]
    if problem == "missing_evidence":
        payload.pop("physics_contract")
    elif problem == "operator":
        payload["physics_contract"]["operators"]["adjacency_sha256"] = "0" * 64
    elif problem == "weight":
        payload["physics"]["lambda_pde"] = .3
    elif problem == "equations":
        payload["physics"]["equations"] = ["mass_conservation"]
    elif problem == "recipe_weight":
        constraint["parameters"]["lambda_pde"] = .3
    elif problem == "recipe_rules":
        constraint["parameters"]["equations"] = ["mass_conservation"]
    elif problem == "rule_removed":
        recipe["nodes"].pop()
    elif problem == "zero":
        constraint["parameters"]["lambda_pde"] = 0
    elif problem == "unknown":
        constraint["parameters"]["equations"] = ["unknown"]
    elif problem == "duplicate":
        constraint["parameters"]["equations"] = ["momentum_conservation", "momentum_smoothness"]
    elif problem == "strategy":
        constraint["parameters"]["weight_strategy"] = "gradnorm"
    elif problem == "extra":
        constraint["parameters"]["ignored"] = True
    elif problem == "trainable":
        constraint["trainable"] = True
    else:
        constraint["input_ports"] = ["conditions"]
    repin(values)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        with open_prepared_gnn_candidate(tmp_path / "child", recipe, ref):
            pytest.fail("invalid physics parent yielded")
    assert torch.equal(rng, torch.get_rng_state())
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
