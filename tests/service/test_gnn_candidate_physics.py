"""Internal physics training/recovery, not public PINN candidate admission."""

import copy

import pytest
import torch

from dsnnml.training.fixed_field_physics import FixedFieldPhysics
from tests.service.test_gnn_candidate_training import fit_gnn_candidate, prepared


def contract(model):
    return FixedFieldPhysics(
        {"enabled": True, "equations": ["mass_conservation", "momentum_conservation"], "lambda_pde": .2},
        n_rings=model.config.n_rings, n_sectors=model.config.n_sectors, n_vars=model.config.n_vars,
    ).manifest


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_physics_uses_single_forward_and_restores_exact_epoch(tmp_path, device, aggregator):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    initial, data, budget, lineage, _, _ = prepared(tmp_path, device=device, aggregator=aggregator)
    rules = contract(initial)
    model, restored = copy.deepcopy(initial), copy.deepcopy(initial)
    batches, snapshots = [], []
    hook = model.register_forward_pre_hook(lambda m, args: batches.append((m.training, len(args[0]))))
    rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state(device).clone() if device != "cpu" else None
    expected = fit_gnn_candidate(model, data, budget, lineage, physics_contract=rules, on_epoch=snapshots.append)
    hook.remove()
    assert batches == [(True, 4), (True, 2), (False, 3)] * 3
    assert all(p["gnn_candidate_epoch_version"] == "1.1" and p["physics_contract"] == rules for p in snapshots)
    for record in expected.history:
        assert record["train_total_loss"] == record["train_loss"] + .2 * record["phys_residual"]
        assert record["phys_residual"] > 0
    assert expected.best_epoch == min(expected.history, key=lambda row: row["val_loss"])["epoch"]
    actual = fit_gnn_candidate(restored, data, budget, lineage, physics_contract=rules, resume=snapshots[0])
    assert actual.resumed_from_epoch == 1 and actual.history == expected.history
    assert actual.best_epoch == expected.best_epoch and actual.best_val_loss == expected.best_val_loss
    assert all(torch.equal(value, restored.state_dict()[key]) for key, value in model.state_dict().items())
    assert all(torch.equal(getattr(model, key), getattr(initial, key)) for key in ("basis", "field_mean"))
    assert torch.equal(rng, torch.get_rng_state())
    if cuda_rng is not None:
        assert torch.equal(cuda_rng, torch.cuda.get_rng_state(device))
    # Final-epoch recovery must deliver the best weights without training again.
    final = fit_gnn_candidate(copy.deepcopy(initial), data, budget, lineage, physics_contract=rules,
                              resume=snapshots[-1], on_epoch=lambda _: pytest.fail("unexpected extra epoch"))
    assert final.resumed_from_epoch == 3 and final.history == expected.history


@pytest.mark.parametrize("problem", ["missing_contract", "changed_contract", "changed_operator", "missing_loss", "nan",
                                    "wrong_total", "wrong_version", "disable_physics", "nonphysics_state"])
def test_physics_resume_requires_exact_rules_and_consistent_history(tmp_path, problem):
    initial, data, budget, lineage, _, _ = prepared(tmp_path)
    rules = contract(initial)
    snapshots = []
    fit_gnn_candidate(copy.deepcopy(initial), data, budget, lineage,
                       physics_contract=None if problem == "nonphysics_state" else rules, on_epoch=snapshots.append)
    snapshot = snapshots[0]
    if problem == "missing_contract":
        snapshot.pop("physics_contract")
    elif problem == "changed_contract":
        snapshot["physics_contract"]["lambda_pde"] = .3
    elif problem == "changed_operator":
        snapshot["physics_contract"]["operators"]["adjacency_sha256"] = "0" * 64
    elif problem == "missing_loss":
        snapshot["history"][0].pop("phys_residual")
    elif problem == "nan":
        snapshot["history"][0]["phys_residual"] = float("nan")
    elif problem == "wrong_total":
        snapshot["history"][0]["train_total_loss"] += 1
    elif problem == "wrong_version":
        snapshot["gnn_candidate_epoch_version"] = "1.0"
    elif problem == "disable_physics":
        rules = None
    before, rng = copy.deepcopy(initial.state_dict()), torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        fit_gnn_candidate(initial, data, budget, lineage, physics_contract=rules, resume=snapshot)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(value, before[key]) for key, value in initial.state_dict().items())


def test_physics_changes_gradients_but_not_validation_definition(tmp_path):
    initial, data, budget, lineage, _, _ = prepared(tmp_path)
    ordinary, physical = copy.deepcopy(initial), copy.deepcopy(initial)
    plain = fit_gnn_candidate(ordinary, data, budget, lineage)
    result = fit_gnn_candidate(physical, data, budget, lineage, physics_contract=contract(initial))
    assert any(not torch.equal(value, ordinary.state_dict()[key]) for key, value in physical.named_parameters())
    assert all("phys_residual" not in row for row in plain.history)
    with torch.no_grad():
        conditions = torch.from_numpy(data.conditions[data.validation].copy())
        fields = torch.from_numpy(data.fields[data.validation].copy())
        expected = torch.nn.functional.mse_loss(physical(conditions), (fields - physical.field_mean) @ physical.basis)
    assert result.best_val_loss == pytest.approx(float(expected), rel=1e-6)


@pytest.mark.parametrize("bad", [None, {}, "rules", {"lambda_pde": .2}])
def test_missing_or_malformed_contract_cannot_be_inferred_from_resume(tmp_path, bad):
    initial, data, budget, lineage, _, _ = prepared(tmp_path)
    progress = []
    fit_gnn_candidate(copy.deepcopy(initial), data, budget, lineage, physics_contract=contract(initial), on_epoch=progress.append)
    before, rng = copy.deepcopy(initial.state_dict()), torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        fit_gnn_candidate(initial, data, budget, lineage, physics_contract=bad, resume=progress[0])
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(value, before[key]) for key, value in initial.state_dict().items())
