"""Native field state must bind topology, POD coordinates and canonical data."""

import copy
import os

import numpy as np
import pytest
import torch

from dsnnml.models.gnn_topology import GNNTopologyConfig, GNNTopologyModel
from dsnnml.models.reduction import PODReducer, PODReducerConfig
from dsnnml.service.gnn_snapshot import (
    gnn_dataset_fingerprint,
    save_gnn_snapshot,
    validate_gnn_snapshot,
)

PHYSICS = {"enabled": False, "equations": [], "lambda_pde": 0.0}


def arrays():
    rng = np.random.default_rng(42)
    return (rng.normal(size=(12, 2)).astype(np.float32), rng.normal(size=(12, 12)).astype(np.float32),
            np.arange(8, dtype=np.int64), np.arange(8, 10, dtype=np.int64), np.arange(10, 12, dtype=np.int64))


def fixture(tmp_path, aggregator="sage", device="cpu"):
    values = arrays()
    pod, report = PODReducer.fit(torch.from_numpy(values[1][:8]), n_modes=3, field_variables=["pressure"])
    config = GNNTopologyConfig(n_rings=3, n_sectors=4, cond_dim=2, pod_modes=3, n_vars=1, field_dim=12,
                               input_variables=["position", "angle"], output_variables=["pressure"],
                               hidden_dim=8, n_layers=1, dropout=0., aggregator=aggregator, n_heads=2)
    model = GNNTopologyModel(config).attach_pod(pod).to(device).eval()
    pod_payload = {"config": vars(pod.config), "state_dict": pod.state_dict(), "fit_report": report._asdict()}
    path = tmp_path / "gnn.pt"
    save_gnn_snapshot(path, model, pod_payload, gnn_dataset_fingerprint(*values), PHYSICS)
    return model, pod_payload, path, torch.load(path, map_location="cpu", weights_only=True)


@pytest.mark.parametrize("aggregator", ["sage", "gat"])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_portable_roundtrip_binds_all_fixed_state_without_optimizer(tmp_path, aggregator, device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model, pod_payload, _, payload = fixture(tmp_path, aggregator, device)
    before = torch.get_rng_state().clone()
    with torch.device("meta"):
        expected = GNNTopologyModel(model.config)
    state = validate_gnn_snapshot(payload, vars(model.config), expected.state_dict(), PHYSICS)
    assert torch.equal(before, torch.get_rng_state())
    assert all(value.device.type == "cpu" for value in state.values())
    assert not {"optimizer", "optimizer_state_dict", "history", "completed_epoch", "rng_state"} & set(payload)
    assert payload["resume_supported"] is False
    pod = PODReducer(PODReducerConfig(**pod_payload["config"]))
    pod.load_state_dict(payload["pod"]["state_dict"])
    restored = GNNTopologyModel(model.config).attach_pod(pod).to(device).eval()
    restored.load_state_dict(state)
    data = torch.from_numpy(arrays()[0]).to(device)
    with torch.no_grad():
        torch.testing.assert_close(restored.reconstruct(data), model.reconstruct(data), rtol=0, atol=0)
    if aggregator == "gat":
        assert torch.isneginf(state["nbr_mask"]).any()


@pytest.mark.parametrize("problem", ["schema", "kind", "resume", "config_type", "variables", "topology",
                                    "normalization", "physics", "fingerprint", "keys", "dtype", "nan",
                                    "adjacency", "positions", "pod_config", "pod_keys", "pod_mean", "pod_basis",
                                    "nonorthogonal", "pod_energy", "report_energy", "report_rank", "report_singular"])
def test_bad_snapshot_is_rejected_without_modifying_expected_model_or_rng(tmp_path, problem):
    model, _, _, payload = fixture(tmp_path)
    if problem == "schema":
        payload["schema_version"] = "0.0"
    elif problem == "kind":
        payload["kind"] = "epoch_state"
    elif problem == "resume":
        payload["resume_supported"] = True
    elif problem == "config_type":
        payload["config"]["n_layers"] = True
    elif problem == "variables":
        payload["config"]["input_variables"].reverse()
    elif problem == "topology":
        payload["topology"] = "arbitrary-graph"
    elif problem == "normalization":
        payload["normalization_policy"] = "refitted"
    elif problem == "physics":
        payload["physics"]["lambda_pde"] = .1
    elif problem == "fingerprint":
        payload["dataset_fingerprint"]["training_sha256"] = "not-sha256"
    elif problem == "keys":
        payload["state_dict"].pop("input_proj.bias")
    elif problem == "dtype":
        payload["state_dict"]["input_proj.bias"] = payload["state_dict"]["input_proj.bias"].double()
    elif problem == "nan":
        payload["state_dict"]["input_proj.bias"][0] = float("nan")
    elif problem == "adjacency":
        payload["state_dict"]["adjacency"][0, 0] = 1
    elif problem == "positions":
        payload["state_dict"]["node_pos"][0, 0] = 1
    elif problem == "pod_config":
        payload["pod"]["config"]["field_variables"] = ["temperature"]
    elif problem == "pod_keys":
        payload["pod"]["state_dict"].pop("explained_var")
    elif problem in {"pod_mean", "pod_basis"}:
        key = "field_mean" if problem == "pod_mean" else "basis"
        payload["pod"]["state_dict"][key].add_(1)
    elif problem == "nonorthogonal":
        payload["pod"]["state_dict"]["basis"].mul_(2)
        payload["state_dict"]["basis"].mul_(2)
    elif problem == "pod_energy":
        payload["pod"]["state_dict"]["explained_var"][0] = -1
    elif problem == "report_energy":
        payload["pod"]["fit_report"]["energy_captured"] = .01
    elif problem == "report_rank":
        payload["pod"]["fit_report"]["n_modes"] = True
    elif problem == "report_singular":
        payload["pod"]["fit_report"]["singular_values"][0] = float("inf")
    before, rng = copy.deepcopy(model.state_dict()), torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        validate_gnn_snapshot(payload, vars(model.config), model.state_dict(), PHYSICS)
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("problem", ["mask_nan", "mask_positive_inf", "mask_wrong_neighbor", "index"])
def test_gat_allows_only_the_exact_fixed_mask_and_indices(tmp_path, problem):
    model, _, _, payload = fixture(tmp_path, "gat")
    if problem == "index":
        payload["state_dict"]["nbr_idx"][0, 0] = 1
    else:
        payload["state_dict"]["nbr_mask"][0, 0] = {"mask_nan": float("nan"), "mask_positive_inf": float("inf"),
                                                     "mask_wrong_neighbor": float("-inf")}[problem]
    with pytest.raises(ValueError, match="topology"):
        validate_gnn_snapshot(payload, vars(model.config), model.state_dict(), PHYSICS)


@pytest.mark.parametrize("key,value", [("n_rings", True), ("pod_modes", 0), ("field_dim", None),
                                       ("dropout", float("nan")), ("attn_leaky_slope", float("inf")),
                                       ("aggregator", "unknown")])
def test_even_matching_invalid_expected_configuration_is_rejected(tmp_path, key, value):
    model, _, _, payload = fixture(tmp_path)
    configuration = copy.deepcopy(vars(model.config))
    configuration[key] = value
    payload["config"] = configuration
    with pytest.raises(ValueError):
        validate_gnn_snapshot(payload, configuration, model.state_dict(), PHYSICS)


def test_fingerprint_cancellation_propagates_without_changing_arrays():
    values = arrays()
    before = [value.copy() for value in values]
    def cancel():
        raise RuntimeError("fingerprint canceled")
    with pytest.raises(RuntimeError, match="fingerprint canceled"):
        gnn_dataset_fingerprint(*values, check=cancel)
    assert all(np.array_equal(left, right) for left, right in zip(before, values))


def test_data_identity_is_canonical_partition_sensitive_and_rng_free():
    values = arrays()
    before = torch.get_rng_state().clone()
    base = gnn_dataset_fingerprint(*values)
    assert base == gnn_dataset_fingerprint(*(np.asfortranarray(value) for value in values))
    changed = list(copy.deepcopy(values))
    changed[1][10] += 1
    observed = gnn_dataset_fingerprint(*changed)
    assert observed["sha256"] != base["sha256"] and observed["training_sha256"] == base["training_sha256"]
    changed[2], changed[3] = np.arange(2, 10, dtype=np.int64), np.arange(2, dtype=np.int64)
    observed = gnn_dataset_fingerprint(*changed)
    assert observed["training_sha256"] != base["training_sha256"]
    assert observed["split_sha256"] != base["split_sha256"]
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("problem", ["nan", "float64", "duplicate", "missing", "index_type", "empty"])
def test_invalid_canonical_data_and_partitions_rejected(problem):
    values = list(arrays())
    if problem == "nan":
        values[1][0, 0] = np.nan
    elif problem == "float64":
        values[0] = values[0].astype(np.float64)
    elif problem == "duplicate":
        values[4][0] = 0
    elif problem == "missing":
        values[4] = values[4][:1]
    elif problem == "index_type":
        values[2] = values[2].astype(np.float32)
    else:
        values[3] = values[3][:0]
    with pytest.raises(ValueError):
        gnn_dataset_fingerprint(*values)


@pytest.mark.parametrize("failure", ["write", "replace", "cancel", "unattached"])
def test_atomic_save_failure_preserves_existing_snapshot(tmp_path, monkeypatch, failure):
    model, pod, path, payload = fixture(tmp_path)
    before = path.read_bytes()
    if failure == "unattached":
        model._pod_attached = False
    elif failure in {"write", "replace"}:
        def fail(*args, **kwargs):
            raise OSError("injected storage failure")
        monkeypatch.setattr(torch if failure == "write" else os, "save" if failure == "write" else "replace", fail)
    def check():
        if failure == "cancel" and list(tmp_path.glob(".*.tmp")):
            raise RuntimeError("injected cancellation after serialization")
    with pytest.raises((OSError, RuntimeError, ValueError)):
        save_gnn_snapshot(path, model, pod, payload["dataset_fingerprint"], PHYSICS, check=check)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob(".*.tmp"))


def test_explicit_physics_contract_roundtrip_and_required_evidence(tmp_path):
    from dsnnml.training.fixed_field_physics import FixedFieldPhysics

    model, pod, path, payload = fixture(tmp_path)
    physics = {"enabled": True, "equations": ["mass_conservation", "momentum_conservation"], "lambda_pde": .1}
    rules = FixedFieldPhysics(physics, n_rings=3, n_sectors=4, n_vars=1)
    # Old inference-only provenance remains readable, but is not training evidence.
    payload["physics"] = physics
    validate_gnn_snapshot(payload, vars(model.config), model.state_dict(), physics)
    with pytest.raises(ValueError, match="field physics contract"):
        validate_gnn_snapshot(payload, vars(model.config), model.state_dict(), physics,
                              require_physics_contract=True)
    assert "physics_contract" not in payload
    manifest = rules.manifest
    save_gnn_snapshot(path, model, pod, payload["dataset_fingerprint"], physics, physics_contract=manifest)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    manifest["operators"].clear()
    assert saved["physics_contract"] == rules.manifest
    before = torch.get_rng_state().clone()
    validate_gnn_snapshot(saved, vars(model.config), model.state_dict(), physics, require_physics_contract=True)
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("problem", ["missing", "null", "operator", "equations", "weight", "topology", "extra", "disabled"])
def test_physics_contract_rejected_before_state_install_or_file_replacement(tmp_path, problem):
    from dsnnml.training.fixed_field_physics import FixedFieldPhysics

    model, pod, path, payload = fixture(tmp_path)
    physics = {"enabled": True, "equations": ["mass_conservation"], "lambda_pde": .1}
    rules = FixedFieldPhysics(physics, n_rings=3, n_sectors=4, n_vars=1)
    payload["physics"] = physics
    manifest = rules.manifest
    if problem == "missing":
        manifest = {}
    elif problem == "null":
        manifest = None
    elif problem == "operator":
        manifest["operators"]["area_weights_sha256"] = "0" * 64
    elif problem == "equations":
        manifest["equations"] = ["momentum_conservation"]
    elif problem == "weight":
        manifest["lambda_pde"] = .2
    elif problem == "topology":
        manifest["n_rings"] = 4
    elif problem == "extra":
        manifest["extra"] = True
    else:
        physics = dict(PHYSICS)
        payload["physics"] = physics
    payload["physics_contract"] = manifest
    original, rng = path.read_bytes(), torch.get_rng_state().clone()
    state = copy.deepcopy(model.state_dict())
    with pytest.raises(ValueError):
        validate_gnn_snapshot(payload, vars(model.config), model.state_dict(), physics)
    if manifest is not None:
        with pytest.raises(ValueError):
            save_gnn_snapshot(path, model, pod, payload["dataset_fingerprint"], physics, physics_contract=manifest)
    assert path.read_bytes() == original
    assert not list(tmp_path.glob(".*.tmp"))
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(value, state[key]) for key, value in model.state_dict().items())
