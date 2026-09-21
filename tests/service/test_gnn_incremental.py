import copy
import hashlib
import json

import pytest
import torch

from dsnnml.models.gnn_topology import GNNTopologyConfig, GNNTopologyModel
from dsnnml.models.reduction import PODReducer, PODReducerConfig
from dsnnml.service.gnn_incremental import load_gnn_parent, validate_gnn_parent
from dsnnml.service.gnn_snapshot import gnn_dataset_fingerprint
from tests.service.test_gnn_parent_snapshot import parent_fixture
from tests.service.test_gnn_snapshot import arrays


def changed_data():
    values = arrays()
    values[0][:8] += .25
    values[1][:8] += .1
    return values, gnn_dataset_fingerprint(*values)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("restored", [False, True])
def test_exact_inheritance_new_optimizer_frozen_pod_without_refitting(tmp_path, monkeypatch, device, restored):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    parent, native, _, _, spec = parent_fixture(tmp_path, restored)
    payload = torch.load(native, map_location="cpu", weights_only=True)
    model = GNNTopologyModel(GNNTopologyConfig(**payload["config"])).to(device)
    data, identity = changed_data()
    before = {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    rng = torch.get_rng_state().clone()
    monkeypatch.setattr(PODReducer, "fit", lambda *a, **kw: pytest.fail("parent POD must not be refitted"))
    pod_payload, lineage = load_gnn_parent(tmp_path / "child", spec, model, identity)
    assert torch.equal(rng, torch.get_rng_state())
    assert model._pod_attached and lineage["optimizer"] == "new_Adam" and not lineage["auto_publish"]
    assert all(torch.equal(v.cpu(), payload["state_dict"][k]) for k, v in model.state_dict().items())
    reducer = PODReducer(PODReducerConfig(**pod_payload["config"])).to(device)
    reducer.load_state_dict(pod_payload["state_dict"])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    assert not optimizer.state
    model.train()
    optimizer.zero_grad()
    target = reducer.encode(torch.from_numpy(data[1][:8]).to(device))
    loss = torch.nn.functional.mse_loss(model(torch.from_numpy(data[0][:8]).to(device)), target)
    loss.backward()
    optimizer.step()
    assert any(not torch.equal(v.cpu(), payload["state_dict"][k]) for k, v in model.named_parameters())
    for name in ("field_mean", "basis"):
        assert torch.equal(model.state_dict()[name].cpu(), payload["state_dict"][name])
        assert torch.equal(pod_payload["state_dict"][name], payload["pod"]["state_dict"][name])
    assert before == {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}


@pytest.mark.parametrize("problem", ["same", "only_holdout", "only_split", "bad_identity", "variables", "pinn",
                                    "pod_mismatch", "nan", "configuration", "self"])
def test_compatibility_failure_preserves_model_and_rng(tmp_path, problem):
    parent, native, manifest_path, manifest, spec = parent_fixture(tmp_path)
    payload = torch.load(native, map_location="cpu", weights_only=True)
    model = GNNTopologyModel(GNNTopologyConfig(**copy.deepcopy(payload["config"])))
    _, identity = changed_data()
    if problem == "same":
        identity = payload["dataset_fingerprint"]
    elif problem == "only_holdout":
        values = arrays()
        values[1][-1] += 1
        identity = gnn_dataset_fingerprint(*values)
    elif problem == "only_split":
        values = arrays()
        identity = gnn_dataset_fingerprint(values[0], values[1], values[2][::-1], *values[3:])
    elif problem == "bad_identity":
        identity["training_sha256"] = "bad"
    elif problem == "variables":
        payload["config"]["input_variables"].reverse()
    elif problem == "pinn":
        payload["physics"] = {"enabled": True, "equations": ["continuity"], "lambda_pde": .1}
    elif problem == "pod_mismatch":
        payload["pod"]["state_dict"]["field_mean"].add_(1)
    elif problem == "nan":
        payload["state_dict"]["basis"][0, 0] = float("nan")
    elif problem == "configuration":
        payload["config"]["dropout"] = .2
    torch.save(payload, native)
    record = manifest["artifact_integrity"]["native_snapshot"]
    record["size_bytes"] = native.stat().st_size
    spec["checkpoint_sha256"] = record["sha256"] = hashlib.sha256(native.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    before = {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    state, rng = copy.deepcopy(model.state_dict()), torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        load_gnn_parent(parent if problem == "self" else tmp_path / "child", spec, model, identity)
    assert not model._pod_attached
    assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())
    assert torch.equal(rng, torch.get_rng_state())
    assert before == {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}


def test_meta_compatibility_does_not_allocate_candidate_weights(tmp_path):
    _, native, _, _, _ = parent_fixture(tmp_path)
    payload = torch.load(native, map_location="cpu", weights_only=True)
    with torch.device("meta"):
        model = GNNTopologyModel(GNNTopologyConfig(**payload["config"]))
    _, identity = changed_data()
    assert validate_gnn_parent(payload, vars(model.config), model.state_dict(), identity) is payload["state_dict"]
