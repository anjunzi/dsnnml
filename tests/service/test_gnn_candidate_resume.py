import copy

import pytest
import torch

from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_gnn_candidate_training import fit_gnn_candidate, prepared


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_persisted_complete_epoch_matches_uninterrupted_dropout_training(tmp_path, device, aggregator):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    original, data, budget, lineage, _, _ = prepared(tmp_path, device=device, aggregator=aggregator)
    baseline, interrupted, restored = (copy.deepcopy(original) for _ in range(3))
    expected = fit_gnn_candidate(baseline, data, budget, lineage)
    store = RunCheckpointStore(tmp_path / "candidate/checkpoints/in_progress", component="GNNTopologyModel",
                               node_id="network", execution_fingerprint="c" * 64, run_id="candidate")
    def save(payload):
        store.save({"candidate_state": payload}, completed_epoch=payload["completed_epoch"])
    def fail(point):
        if point == "gnn_candidate_epoch_complete":
            raise RuntimeError("interrupted after epoch")
    with pytest.raises(RuntimeError, match="interrupted"):
        fit_gnn_candidate(interrupted, data, budget, lineage, check=fail, on_epoch=save)
    payload, status = store.load(store.root)
    assert status == "restored" and payload["completed_epoch"] == 1
    before = {p: p.read_bytes() for p in store.root.iterdir() if p.is_file()}
    rng = torch.get_rng_state().clone()
    actual = fit_gnn_candidate(restored, data, budget, lineage, resume=payload["candidate_state"])
    assert actual.resumed_from_epoch == 1 and actual.completed_epoch == expected.completed_epoch == 3
    assert actual.history == expected.history and actual.best_epoch == expected.best_epoch
    assert all(torch.equal(value, restored.state_dict()[key]) for key, value in baseline.state_dict().items())
    assert torch.equal(rng, torch.get_rng_state())
    assert before == {p: p.read_bytes() for p in store.root.iterdir() if p.is_file()}


@pytest.fixture
def recovery(tmp_path):
    model, data, budget, lineage, _, _ = prepared(tmp_path)
    initial, progress = copy.deepcopy(model), []
    fit_gnn_candidate(model, data, budget, lineage, on_epoch=progress.append)
    return initial, data, budget, lineage, progress[0]


@pytest.mark.parametrize("problem", ["identity", "parent_hash", "data", "budget", "device", "config", "schema", "extra",
                                    "epoch_bool", "epoch_range", "history", "history_lr", "history_nan", "best_epoch", "best_value",
                                    "model_nan", "model_key", "model_dtype", "pod", "topology", "best_state",
                                    "optimizer_group", "optimizer_missing", "moment_nan", "moment_negative", "step",
                                    "scheduler", "cpu_rng", "sampler", "cuda_on_cpu"])
def test_invalid_resume_rejected_without_partial_model_or_rng_install(recovery, problem):
    model, data, budget, lineage, payload = recovery
    if problem == "identity":
        payload["candidate_id"] = "another-candidate"
    elif problem == "parent_hash":
        payload["lineage"]["checkpoint_sha256"] = "0" * 64
    elif problem == "data":
        payload["dataset_fingerprint"]["training_sha256"] = "0" * 64
    elif problem == "budget":
        payload["training_parameters"]["epochs"] = 4
    elif problem == "device":
        payload["training_device"] = "cuda:0"
    elif problem == "config":
        payload["model_config"]["dropout"] = .3
    elif problem == "schema":
        payload["gnn_candidate_epoch_version"] = "0.0"
    elif problem == "extra":
        payload["unknown"] = 1
    elif problem == "epoch_bool":
        payload["completed_epoch"] = True
    elif problem == "epoch_range":
        payload["completed_epoch"] = 0
    elif problem == "history":
        payload["history"] = []
    elif problem == "history_lr":
        payload["history"][0]["lr"] *= 2
    elif problem == "history_nan":
        payload["history"][0]["val_loss"] = float("nan")
    elif problem == "best_epoch":
        payload["best_epoch"] = 2
    elif problem == "best_value":
        payload["best_val_loss"] += 1
    elif problem == "model_nan":
        payload["model_state_dict"]["input_proj.weight"][0, 0] = float("nan")
    elif problem == "model_key":
        payload["model_state_dict"].pop("input_proj.weight")
    elif problem == "model_dtype":
        payload["model_state_dict"]["input_proj.weight"] = payload["model_state_dict"]["input_proj.weight"].double()
    elif problem == "pod":
        payload["model_state_dict"]["basis"][0, 0] += 1
    elif problem == "topology":
        payload["model_state_dict"]["adjacency"][0, 0] += 1
    elif problem == "best_state":
        payload["best_state_dict"]["input_proj.weight"][0, 0] += 1
    elif problem == "optimizer_group":
        payload["optimizer_state_dict"]["param_groups"][0]["weight_decay"] = .1
    elif problem == "optimizer_missing":
        payload["optimizer_state_dict"]["state"].pop(0)
    elif problem == "moment_nan":
        payload["optimizer_state_dict"]["state"][0]["exp_avg"].fill_(float("nan"))
    elif problem == "moment_negative":
        payload["optimizer_state_dict"]["state"][0]["exp_avg_sq"].fill_(-1)
    elif problem == "step":
        payload["optimizer_state_dict"]["state"][0]["step"].fill_(1)
    elif problem == "scheduler":
        payload["scheduler_state_dict"]["T_max"] += 1
    elif problem == "cpu_rng":
        payload["torch_rng_state"] = torch.zeros(1, dtype=torch.uint8)
    elif problem == "sampler":
        payload["data_loader_generator_state"] = torch.Generator().manual_seed(999).get_state()
    else:
        payload["cuda_rng_state"] = torch.zeros(1, dtype=torch.uint8)
    state, rng = copy.deepcopy(model.state_dict()), torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        fit_gnn_candidate(model, data, budget, lineage, resume=payload)
    assert all(torch.equal(value, state[key]) for key, value in model.state_dict().items())
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("early_stop", [False, True])
def test_final_epoch_resume_does_not_repeat_updates_or_extend_early_stop(tmp_path, early_stop):
    model, data, budget, lineage, _, _ = prepared(tmp_path)
    initial, progress = copy.deepcopy(model), []
    if early_stop:
        budget.update(lr=1e-30, patience=1)
    expected = fit_gnn_candidate(model, data, budget, lineage, on_epoch=progress.append)
    assert expected.completed_epoch == (2 if early_stop else 3)
    def no_batch(point):
        assert "batch" not in point
    actual = fit_gnn_candidate(initial, data, budget, lineage, resume=progress[-1], check=no_batch,
                               on_epoch=lambda payload: pytest.fail("repeated completed epoch"))
    assert actual.completed_epoch == actual.resumed_from_epoch == expected.completed_epoch
    assert actual.stopped_early == early_stop and actual.history == expected.history
    assert all(torch.equal(value, initial.state_dict()[key]) for key, value in model.state_dict().items())


def test_different_candidate_cannot_reuse_identical_parent_data_budget(recovery):
    model, data, budget, lineage, payload = recovery
    with pytest.raises(ValueError, match="identity"):
        fit_gnn_candidate(model, data, budget, lineage, resume=payload, candidate_id="other")


def test_cancel_during_resume_validation_does_not_install_state(recovery):
    model, data, budget, lineage, payload = recovery
    state, rng = copy.deepcopy(model.state_dict()), torch.get_rng_state().clone()
    def check(point):
        if point == "gnn_candidate_resume_tensor":
            raise RuntimeError("cancel validation")
    with pytest.raises(RuntimeError, match="cancel validation"):
        fit_gnn_candidate(model, data, budget, lineage, resume=payload, check=check)
    assert all(torch.equal(value, state[key]) for key, value in model.state_dict().items())
    assert torch.equal(rng, torch.get_rng_state())
