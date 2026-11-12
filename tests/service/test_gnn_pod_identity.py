"""Synthetic tensor provenance tests: no POD fit or optimizer training."""
import copy
import hashlib
import json

import pytest
import torch

from dsnnml.domain.algorithm_definition import validate_algorithm_definition
from dsnnml.domain.gnn_incremental import validate_frozen_field_recipe
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.domain.pod_identity import validate_pod_identity
from dsnnml.models.gnn_topology import GNNTopologyConfig, GNNTopologyModel
from dsnnml.models.reduction import PODReducer, PODReducerConfig
from dsnnml.service.gnn_snapshot import save_gnn_snapshot, validate_gnn_snapshot
from tests.domain.test_algorithm_definition import draft
from tests.service.test_field_design_plan import recipe

PHYSICS = {"enabled": False, "equations": [], "lambda_pde": 0.0}
IDENTITY = {"kind": "graph-field-arrays-v1", "sha256": "1" * 64,
            "training_sha256": "2" * 64, "split_sha256": "3" * 64}


def definition(modes=3, version="1"):
    raw = draft("PODReducer")
    raw["configuration"]["n_modes"] = modes
    raw["component_version"] = version
    return validate_algorithm_definition(raw, require_digest=False)


def synthetic():
    pod = PODReducer(PODReducerConfig(field_dim=12, n_modes=3, field_variables=["pressure"]))
    pod.basis.copy_(torch.eye(12, 3))
    pod.explained_var.copy_(torch.tensor([.5, .3, .2]))
    model = GNNTopologyModel(GNNTopologyConfig(n_rings=3, n_sectors=4, cond_dim=2, pod_modes=3,
        n_vars=1, field_dim=12, hidden_dim=8, n_layers=1, dropout=0., aggregator="sage", n_heads=1,
        input_variables=["position", "angle"], output_variables=["pressure"])).attach_pod(pod)
    payload = {"config": vars(pod.config), "state_dict": pod.state_dict(),
        "fit_report": {"field_dim": 12, "n_modes": 3, "n_snapshots": 8,
                       "energy_captured": 1., "compress_ratio": .25, "singular_values": [3., 2., 1.]}}
    return model, payload


@pytest.mark.parametrize("modes", [None, 3])
def test_snapshot_roundtrip_keeps_definition_without_fitting(tmp_path, monkeypatch, modes):
    def forbidden(*args, **kwargs):
        pytest.fail("identity validation must not fit POD")

    monkeypatch.setattr(PODReducer, "fit", forbidden)
    model, pod = synthetic()
    pinned = definition(modes)
    pod["component_definition"] = copy.deepcopy(pinned)
    path = tmp_path / "snapshot.pt"
    save_gnn_snapshot(path, model, pod, IDENTITY, PHYSICS)
    restored = torch.load(path, map_location="cpu", weights_only=True)
    assert restored["pod"]["component_definition"] == pinned
    rng = torch.get_rng_state().clone()
    validate_gnn_snapshot(restored, vars(model.config), model.state_dict(), PHYSICS)
    validate_pod_identity(restored["pod"], expected_definition=pinned)
    assert torch.equal(rng, torch.get_rng_state())
    for key, value in pod["state_dict"].items():
        assert torch.equal(restored["pod"]["state_dict"][key], value)
    pod["component_definition"]["display_name"] = "changed"
    assert restored["pod"]["component_definition"] == pinned


def test_preset_snapshot_has_no_synthetic_identity(tmp_path):
    model, pod = synthetic()
    path = tmp_path / "preset.pt"
    save_gnn_snapshot(path, model, pod, IDENTITY, PHYSICS)
    restored = torch.load(path, weights_only=True)
    assert set(restored["pod"]) == {"config", "state_dict", "fit_report"}
    assert validate_pod_identity(restored["pod"], expected_definition=None) is None


@pytest.mark.parametrize("problem", ["digest", "type", "modes", "null", "unknown"])
def test_bad_provenance_cannot_replace_saved_file(tmp_path, problem):
    model, pod = synthetic()
    path = tmp_path / "snapshot.pt"
    save_gnn_snapshot(path, model, pod, IDENTITY, PHYSICS)
    before = path.read_bytes()
    pod["component_definition"] = definition()
    if problem == "digest":
        pod["component_definition"]["definition_sha256"] = "0" * 64
    elif problem == "type":
        pod["component_definition"] = validate_algorithm_definition(draft("DMDReducer"), require_digest=False)
    elif problem == "modes":
        pod["component_definition"] = definition(2)
    elif problem == "null":
        pod["component_definition"] = None
    else:
        pod["component_definition"]["basis_path"] = "untrusted.pt"
    with pytest.raises(ValueError):
        save_gnn_snapshot(path, model, pod, IDENTITY, PHYSICS)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("problem", ["missing", "injected", "version", "configuration"])
def test_frozen_parent_identity_cannot_be_replaced(problem):
    _, pod = synthetic()
    expected = definition()
    pod["component_definition"] = copy.deepcopy(expected)
    if problem == "missing":
        pod.pop("component_definition")
    elif problem == "injected":
        expected = None
    elif problem == "version":
        pod["component_definition"] = definition(version="2")
    else:
        pod["component_definition"] = definition(None)
    with pytest.raises(ValueError, match="frozen"):
        validate_pod_identity(pod, expected_definition=expected)


def test_recipe_freezes_pod_definition_even_for_same_shape():
    parent = recipe(3)
    candidate = copy.deepcopy(parent)
    candidate["nodes"][1]["parameters"].update(epochs=1, lr=.001)
    validate_frozen_field_recipe(ModelGraph.from_dict(parent), ModelGraph.from_dict(candidate))
    candidate["nodes"][0]["parameters"]["component_definition"] = definition(version="2")
    with pytest.raises(ValueError, match="preserve"):
        validate_frozen_field_recipe(ModelGraph.from_dict(parent), ModelGraph.from_dict(candidate))


@pytest.mark.parametrize("problem", [None, "missing", "version", "injected"])
def test_candidate_preparation_binds_recipe_and_pinned_snapshot(tmp_path, monkeypatch, problem):
    from dsnnml.service.gnn_candidate_runtime import open_prepared_gnn_candidate
    from tests.service import test_gnn_parent_snapshot as parents
    from tests.service.test_gnn_candidate_runtime import prepared

    def synthetic_fixture(root, aggregator):
        model, pod = synthetic()
        path = root / "gnn.pt"
        save_gnn_snapshot(path, model, pod, IDENTITY, PHYSICS)
        return model, pod, path, torch.load(path, weights_only=True)

    def forbidden(*args, **kwargs):
        pytest.fail("candidate preparation must not fit POD")

    monkeypatch.setattr(parents, "fixture", synthetic_fixture)
    monkeypatch.setattr(PODReducer, "fit", forbidden)
    parent, candidate, ref, payload, native, manifest_path, manifest = prepared(tmp_path)
    pinned = definition()
    if problem != "injected":
        candidate["nodes"][0]["parameters"] = {"component_definition": pinned}
    source = copy.deepcopy(candidate)
    source["nodes"][1]["parameters"].pop("incremental")
    (parent / "order.json").write_text(json.dumps({"recipe_snapshot": source}), encoding="utf-8")
    if problem != "missing":
        payload["pod"]["component_definition"] = definition(version="2") if problem == "version" else pinned
    torch.save(payload, native)
    record = manifest["artifact_integrity"]["native_snapshot"]
    record["size_bytes"] = native.stat().st_size
    record["sha256"] = hashlib.sha256(native.read_bytes()).hexdigest()
    candidate["nodes"][1]["parameters"]["incremental"]["checkpoint_sha256"] = record["sha256"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    if problem:
        with pytest.raises(ValueError, match="frozen"):
            with open_prepared_gnn_candidate(tmp_path / "child", candidate, ref):
                pytest.fail("mismatched identity was admitted")
    else:
        with open_prepared_gnn_candidate(tmp_path / "child", candidate, ref) as (_, _, actual, _):
            assert actual["pod"]["component_definition"] == pinned
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
