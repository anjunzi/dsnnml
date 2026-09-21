import copy
import hashlib
import json

import numpy as np
import pytest
import torch

from dsnnml.models.gnn_topology import GNNTopologyConfig, GNNTopologyModel
from dsnnml.models.reduction import PODReducer
from dsnnml.service.gnn_candidate_data import open_gnn_candidate_data
from dsnnml.service.gnn_incremental import load_gnn_parent
from dsnnml.service.gnn_snapshot import gnn_dataset_fingerprint
from dsnnml.training.gnn_candidate import fit_gnn_candidate as _fit_gnn_candidate
from tests.service.test_gnn_candidate_data import fixture, repin
from tests.service.test_gnn_parent_snapshot import parent_fixture


def fit_gnn_candidate(*args, **kwargs):
    kwargs.setdefault("candidate_id", "candidate")
    return _fit_gnn_candidate(*args, **kwargs)


def prepared(tmp_path, *, device="cpu", aggregator="sage"):
    parent, native, manifest_path, manifest, spec = parent_fixture(tmp_path, aggregator=aggregator)
    payload = torch.load(native, map_location="cpu", weights_only=True)
    payload["config"]["dropout"] = .2
    torch.save(payload, native)
    record = manifest["artifact_integrity"]["native_snapshot"]
    record["size_bytes"] = native.stat().st_size
    spec["checkpoint_sha256"] = record["sha256"] = hashlib.sha256(native.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest))
    path, ref, parameters = fixture(tmp_path)
    with np.load(path) as archive:
        arrays = {key: archive[key] + .1 for key in archive.files}
    np.savez_compressed(path, **arrays)
    repin(path, ref)
    with open_gnn_candidate_data(ref, parameters) as (_, data, identity):
        model = GNNTopologyModel(GNNTopologyConfig(**payload["config"])).to(device)
        _, lineage = load_gnn_parent(tmp_path / "child", spec, model, identity)
    budget = {"epochs": 3, "batch_size": 4, "lr": .002, "seed": 13, "patience": 3}
    return model, data, budget, lineage, payload, parent


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_actual_minibatches_frozen_pod_new_adam_and_deterministic_dropout(tmp_path, monkeypatch, device, aggregator):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model, data, budget, lineage, parent_state, parent = prepared(tmp_path, device=device, aggregator=aggregator)
    twin = copy.deepcopy(model)
    files = {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state(device).clone() if device != "cpu" else None
    monkeypatch.setattr(PODReducer, "fit", lambda *a, **kw: pytest.fail("candidate must not refit POD"))
    batches, steps, progress = [], [], []
    hook = model.register_forward_pre_hook(lambda m, args: batches.append((m.training, len(args[0]))))
    original = torch.optim.Adam.step
    def step(optimizer, *args, **kwargs):
        if not steps:
            assert not optimizer.state
            assert all(torch.equal(v.cpu(), parent_state["state_dict"][k]) for k, v in model.state_dict().items())
        steps.append(1)
        return original(optimizer, *args, **kwargs)
    monkeypatch.setattr(torch.optim.Adam, "step", step)
    result = fit_gnn_candidate(model, data, budget, lineage, on_epoch=progress.append)
    hook.remove()
    assert batches == [(True, 4), (True, 2), (False, 3)] * 3
    assert len(steps) == 6 and result.completed_epoch == 3
    assert result.best_epoch == min(result.history, key=lambda item: item["val_loss"])["epoch"]
    assert torch.equal(cpu_rng, torch.get_rng_state())
    if cuda_rng is not None:
        assert torch.equal(cuda_rng, torch.cuda.get_rng_state(device))
    assert any(not torch.equal(v.cpu(), parent_state["state_dict"][k]) for k, v in model.named_parameters())
    for key in ("basis", "field_mean"):
        assert torch.equal(model.state_dict()[key].cpu(), parent_state["state_dict"][key])
    assert [p["scheduler_state_dict"]["last_epoch"] for p in progress] == [1, 2, 3]
    assert progress[-1]["history"][-1]["lr"] == 0.
    assert all(value.device.type == "cpu" for p in progress for value in p["model_state_dict"].values())
    assert len(progress[0]["history"]) == 1 and len(progress[-1]["history"]) == 3
    assert files == {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    twin_result = fit_gnn_candidate(twin, data, budget, lineage)
    assert result == twin_result
    assert all(torch.equal(value, twin.state_dict()[key]) for key, value in model.state_dict().items())


def test_changed_seed_changes_sampling_and_updates(tmp_path):
    model, data, budget, lineage, _, _ = prepared(tmp_path)
    twin = copy.deepcopy(model)
    fit_gnn_candidate(model, data, budget, lineage)
    fit_gnn_candidate(twin, data, {**budget, "seed": 14}, lineage)
    assert any(not torch.equal(v, twin.state_dict()[k]) for k, v in model.named_parameters())


def test_large_holdout_batch_is_budgeted_before_any_training(tmp_path, monkeypatch):
    from dataclasses import replace

    from dsnnml.training import gnn_candidate

    model, data, budget, lineage, _, _ = prepared(tmp_path)
    data = replace(data, train=np.arange(2, dtype=np.int64), validation=np.array([2], dtype=np.int64),
                   holdout=np.arange(3, 12, dtype=np.int64))
    lineage["candidate_dataset_fingerprint"] = gnn_dataset_fingerprint(
        data.conditions, data.fields, data.train, data.validation, data.holdout)
    # Scale down the same activation gate so this regression needs no large model.
    per_sample = model.n_nodes * model.config.hidden_dim * (model.config.n_layers + 1)
    monkeypatch.setattr(gnn_candidate, "MAX_ACTIVATION_ELEMENTS", per_sample * 3)
    before, rng = copy.deepcopy(model.state_dict()), torch.get_rng_state().clone()
    with pytest.raises(ValueError, match="activation estimate budget"):
        fit_gnn_candidate(model, data, budget, lineage)
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("key,value", [("epochs", 0), ("epochs", 257), ("batch_size", True), ("batch_size", 1025),
                                     ("seed", -1), ("seed", 2**32), ("patience", 0), ("lr", float("nan")), ("lr", 2)])
def test_invalid_budget_rejected_before_model_or_rng_mutation(tmp_path, key, value):
    model, data, budget, lineage, _, _ = prepared(tmp_path)
    state, rng = copy.deepcopy(model.state_dict()), torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        fit_gnn_candidate(model, data, {**budget, key: value}, lineage)
    assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("point", ["gnn_candidate_train_batch", "gnn_candidate_train_batch_complete",
                                 "gnn_candidate_validation_batch", "gnn_candidate_epoch_complete"])
def test_cancel_restores_rng_and_only_reports_complete_epochs(tmp_path, point):
    model, data, budget, lineage, _, _ = prepared(tmp_path)
    rng, progress = torch.get_rng_state().clone(), []
    def check(value):
        if value == point:
            raise RuntimeError("canceled")
    with pytest.raises(RuntimeError, match="canceled"):
        fit_gnn_candidate(model, data, budget, lineage, check=check, on_epoch=progress.append)
    assert torch.equal(rng, torch.get_rng_state())
    assert len(progress) == (1 if point == "gnn_candidate_epoch_complete" else 0)


def test_epoch_persistence_failure_is_not_silently_swallowed(tmp_path):
    model, data, budget, lineage, _, _ = prepared(tmp_path)
    rng = torch.get_rng_state().clone()
    def fail(payload):
        assert payload["completed_epoch"] == 1
        raise OSError("disk full")
    with pytest.raises(OSError, match="disk full"):
        fit_gnn_candidate(model, data, budget, lineage, on_epoch=fail)
    assert torch.equal(rng, torch.get_rng_state())


def test_complete_epoch_payload_does_not_alias_training_identity(tmp_path):
    model, data, budget, lineage, _, _ = prepared(tmp_path)
    before, progress = copy.deepcopy(lineage), []
    def change(payload):
        progress.append(payload["completed_epoch"])
        payload["training_parameters"]["patience"] = 0
        payload["dataset_fingerprint"]["sha256"] = "0" * 64
        payload["lineage"]["auto_publish"] = True
    result = fit_gnn_candidate(model, data, budget, lineage, on_epoch=change)
    assert result.completed_epoch == 3 and progress == [1, 2, 3]
    assert lineage == before and budget["patience"] == 3


def test_holdout_values_do_not_train_or_select_candidate(tmp_path):
    from dataclasses import replace

    model, data, budget, lineage, _, _ = prepared(tmp_path)
    twin = copy.deepcopy(model)
    expected = fit_gnn_candidate(model, data, budget, lineage)
    fields = data.fields.copy()
    fields[data.holdout] += 1000
    changed = replace(data, fields=fields)
    new_lineage = copy.deepcopy(lineage)
    new_lineage["candidate_dataset_fingerprint"] = gnn_dataset_fingerprint(
        data.conditions, fields, data.train, data.validation, data.holdout)
    actual = fit_gnn_candidate(twin, changed, budget, new_lineage)
    assert actual == expected
    assert all(torch.equal(value, twin.state_dict()[key]) for key, value in model.state_dict().items())


def test_nonfinite_gradients_fail_before_optimizer_step(tmp_path, monkeypatch):
    model, data, budget, lineage, _, _ = prepared(tmp_path)
    handle = next(model.parameters()).register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
    state, rng = copy.deepcopy(model.state_dict()), torch.get_rng_state().clone()
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **kw: pytest.fail("nonfinite update applied"))
    try:
        with pytest.raises(ValueError, match="gradients"):
            fit_gnn_candidate(model, data, budget, lineage)
    finally:
        handle.remove()
    assert all(torch.equal(value, state[key]) for key, value in model.state_dict().items())
    assert torch.equal(rng, torch.get_rng_state())
