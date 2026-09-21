import copy
import hashlib
import json

import numpy as np
import pytest
import torch

from dsnnml.service.gnn_candidate_runtime import open_prepared_gnn_candidate
from tests.service.test_gnn_candidate_contract import recipe
from tests.service.test_gnn_candidate_data import fixture, repin
from tests.service.test_gnn_parent_snapshot import parent_fixture


def prepared(tmp_path, aggregator="sage", restored=False):
    parent, native, manifest_path, manifest, spec = parent_fixture(tmp_path, restored, aggregator)
    payload = torch.load(native, map_location="cpu", weights_only=True)
    config = payload["config"]
    source = recipe()
    parameters = source["nodes"][1]["parameters"]
    parameters.update({key: config[key] for key in ("n_rings", "n_sectors", "n_vars", "hidden_dim", "n_layers", "n_heads",
                                                   "dropout", "aggregator", "attn_leaky_slope")})
    parameters.update(condition_variables=config["input_variables"], field_variables=config["output_variables"],
                      train_ratio=.5, val_ratio=.25, test_ratio=.25)
    source["nodes"][0]["parameters"]["n_modes"] = config["pod_modes"]
    (parent / "order.json").write_text(json.dumps({"recipe_snapshot": source, "order_id": "parent-order"}))
    candidate = copy.deepcopy(source)
    candidate["nodes"][1]["parameters"].update(epochs=2, batch_size=4, lr=.0001, seed=42, incremental=spec)
    path, ref, _ = fixture(tmp_path)
    with np.load(path) as archive:
        values = {key: archive[key] + .1 for key in archive.files}
    np.savez_compressed(path, **values)
    repin(path, ref)
    return parent, candidate, ref, payload, native, manifest_path, manifest


@pytest.mark.parametrize("aggregator,restored", [("sage", False), ("sage", True), ("gat", False), ("gat", True)])
def test_full_readonly_preparation_binds_parent_recipe_data_and_snapshot(tmp_path, aggregator, restored):
    parent, candidate, ref, payload, *_ = prepared(tmp_path, aggregator, restored)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    rng = torch.get_rng_state().clone()
    with open_prepared_gnn_candidate(tmp_path / "candidate", candidate, ref) as (parameters, data, actual, identity):
        assert parameters["batch_size"] == 4 and parameters["early_stopping_patience"] == 2
        assert parameters["condition_variables"] == payload["config"]["input_variables"]
        assert len(data.train) == 6 and len(data.validation) == len(data.holdout) == 3
        assert identity["training_sha256"] != payload["dataset_fingerprint"]["training_sha256"]
        assert all(torch.equal(v, actual["state_dict"][k]) for k, v in payload["state_dict"].items())
    assert torch.equal(rng, torch.get_rng_state())
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


@pytest.mark.parametrize("problem", ["split", "variables", "pod_modes", "hidden", "dropout", "decoder", "parent_recipe",
                                    "pin", "parent_pinn", "budget", "batch_bool", "seed", "self", "bad_ref", "modes_mismatch"])
def test_incompatible_runtime_never_yields_prepared_parent(tmp_path, problem):
    parent, candidate, ref, payload, native, manifest_path, manifest = prepared(tmp_path)
    parameters = candidate["nodes"][1]["parameters"]
    if problem == "split":
        parameters["split_seed"] += 1
    elif problem == "variables":
        parameters["condition_variables"].reverse()
    elif problem == "pod_modes":
        candidate["nodes"][0]["parameters"]["n_modes"] += 1
    elif problem == "hidden":
        parameters["hidden_dim"] *= 2
    elif problem == "dropout":
        parameters["dropout"] = .2
    elif problem == "decoder":
        candidate["nodes"][2]["parameters"] = {"extra": 1}
    elif problem == "parent_recipe":
        (parent / "order.json").write_text("{}")
    elif problem == "pin":
        parameters["incremental"]["checkpoint_sha256"] = "0" * 64
    elif problem == "parent_pinn":
        payload["physics"] = {"enabled": True, "equations": ["mass_conservation"], "lambda_pde": .1}
        torch.save(payload, native)
        record = manifest["artifact_integrity"]["native_snapshot"]
        record["size_bytes"] = native.stat().st_size
        parameters["incremental"]["checkpoint_sha256"] = record["sha256"] = hashlib.sha256(native.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest))
    elif problem == "budget":
        parameters["epochs"] = 257
    elif problem == "batch_bool":
        parameters["batch_size"] = True
    elif problem == "seed":
        parameters["seed"] = 2**32
    elif problem == "bad_ref":
        ref["metadata"]["topology"] = {"n_rings": 4, "n_sectors": 3, "n_vars": 1}
    elif problem == "modes_mismatch":
        candidate["nodes"][0]["parameters"]["n_modes"] = 2
        source = copy.deepcopy(candidate)
        source["nodes"][1]["parameters"].pop("incremental")
        (parent / "order.json").write_text(json.dumps({"recipe_snapshot": source}))
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        with open_prepared_gnn_candidate(parent if problem == "self" else tmp_path / "candidate", candidate, ref):
            pytest.fail("incompatible parent prepared")
    assert torch.equal(rng, torch.get_rng_state())
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_parent_preparation_cancel_has_no_file_effects(tmp_path):
    _, candidate, ref, *_ = prepared(tmp_path)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    def check(point):
        if point == "gnn_candidate_parent_semantics":
            raise RuntimeError("canceled")
    with pytest.raises(RuntimeError, match="canceled"):
        with open_prepared_gnn_candidate(tmp_path / "candidate", candidate, ref, check=check):
            pytest.fail("canceled preparation yielded")
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}


def test_runtime_budget_guard_cannot_be_bypassed_by_completed_stage_reuse(tmp_path, monkeypatch):
    from dsnnml.training import gnn_candidate

    _, candidate, ref, *_ = prepared(tmp_path)
    monkeypatch.setattr(gnn_candidate, "MAX_ACTIVATION_ELEMENTS", 1)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="activation estimate budget"):
        with open_prepared_gnn_candidate(tmp_path / "candidate", candidate, ref):
            pytest.fail("unsafe batch admitted before stage reuse")
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
