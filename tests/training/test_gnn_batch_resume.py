"""Two-epoch CPU candidate recovery, without public service admission."""

import copy

import pytest
import torch

from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_gnn_candidate_physics import contract
from tests.service.test_gnn_candidate_training import fit_gnn_candidate, prepared

pytestmark = pytest.mark.filterwarnings("error:Detected call of:UserWarning")


@pytest.mark.parametrize("physics", [False, True])
@pytest.mark.parametrize("aggregator", ["sage", "gat"])
@pytest.mark.parametrize("boundary", [1, 2, 3, 4])
def test_each_complete_update_restores_dropout_and_loss_exactly(tmp_path, physics, aggregator, boundary):
    initial, data, budget, lineage, _, _ = prepared(tmp_path, aggregator=aggregator)
    budget["epochs"] = 2
    rules = contract(initial) if physics else None
    baseline, interrupted, restored = (copy.deepcopy(initial) for _ in range(3))
    expected = fit_gnn_candidate(baseline, data, budget, lineage, physics_contract=rules)
    snapshots, calls = [], []
    store = RunCheckpointStore(tmp_path / "source/checkpoints/in_progress", component="GNNTopologyModel",
                               node_id="network", execution_fingerprint="c" * 64, run_id="source")

    def save(payload):
        store.save({"candidate_state": payload}, completed_epoch=payload["completed_epoch"],
                   completed_batches=payload["completed_batches"])
        snapshots.append(payload)
        calls.append(1)
        if len(calls) == boundary:
            raise RuntimeError("after committed update")

    with pytest.raises(RuntimeError, match="committed update"):
        fit_gnn_candidate(interrupted, data, budget, lineage, physics_contract=rules,
                          checkpoint_interval_batches=1, on_batch=save, on_epoch=lambda _: None)
    envelope, status = store.load(store.root)
    assert status == "restored"
    source = envelope["candidate_state"]
    assert envelope["completed_batches"] == snapshots[-1]["completed_batches"]
    files = {p: p.read_bytes() for p in store.root.iterdir() if p.is_file()}
    before = copy.deepcopy(source)
    rng = torch.get_rng_state().clone()
    actual = fit_gnn_candidate(restored, data, budget, lineage, physics_contract=rules, resume=source,
                               checkpoint_interval_batches=1, on_batch=lambda _: None, on_epoch=lambda _: None)
    assert actual.resumed_from_epoch == (boundary - 1) // 2
    assert actual.resumed_from_batch == (boundary - 1) % 2 + 1
    assert actual.history == expected.history and actual.best_epoch == expected.best_epoch
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in baseline.state_dict().items())
    assert all(torch.equal(v, initial.state_dict()[k]) for k, v in restored.named_buffers())
    assert torch.equal(rng, torch.get_rng_state())
    assert source["history"] == before["history"]
    assert files == {p: p.read_bytes() for p in store.root.iterdir() if p.is_file()}
    assert all(torch.equal(v, before["model_state_dict"][k]) for k, v in source["model_state_dict"].items())


@pytest.mark.parametrize("physics", [False, True])
def test_interval_tail_and_finished_snapshot_do_not_repeat_updates(tmp_path, physics):
    initial, data, budget, lineage, _, _ = prepared(tmp_path)
    budget.update(epochs=2, batch_size=5)
    rules = contract(initial) if physics else None
    batches, epochs = [], []
    baseline = copy.deepcopy(initial)
    expected = fit_gnn_candidate(baseline, data, budget, lineage, physics_contract=rules,
                                checkpoint_interval_batches=3, on_batch=batches.append, on_epoch=epochs.append)
    assert [(p["completed_epoch"], p["completed_batches"], p["batch_progress"]["cursor"]) for p in batches] == [(0, 2, 6), (1, 2, 6)]
    restored = copy.deepcopy(initial)
    actual = fit_gnn_candidate(restored, data, budget, lineage, physics_contract=rules, resume=batches[0],
                              checkpoint_interval_batches=3, on_batch=lambda _: None, on_epoch=lambda _: None)
    assert actual.history == expected.history
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in baseline.state_dict().items())

    def no_work(point):
        assert "_batch" not in point

    final = fit_gnn_candidate(copy.deepcopy(initial), data, budget, lineage, physics_contract=rules, resume=epochs[-1],
                             checkpoint_interval_batches=3, on_batch=lambda _: pytest.fail("unexpected batch"),
                             on_epoch=lambda _: pytest.fail("unexpected epoch"), check=no_work)
    assert final.resumed_from_epoch == 2 and final.resumed_from_batch == 0
    assert final.history == expected.history


@pytest.mark.parametrize("problem", ["loss", "physics", "step", "missing", "interval", "parent", "no_opt_in"])
def test_corrupt_first_batch_is_not_retrained(tmp_path, monkeypatch, problem):
    initial, data, budget, lineage, _, _ = prepared(tmp_path)
    budget["epochs"] = 2
    snapshots = []

    def interrupt(payload):
        snapshots.append(payload)
        raise OSError("persisted then failed")

    with pytest.raises(OSError, match="persisted then failed"):
        fit_gnn_candidate(copy.deepcopy(initial), data, budget, lineage,
                          checkpoint_interval_batches=1, on_batch=interrupt, on_epoch=lambda _: None)
    source = snapshots[0]
    if problem == "loss":
        source["batch_progress"]["train_total"] = -1
    elif problem == "physics":
        source["physics_total"] = float("nan")
    elif problem == "step":
        source["optimizer_state_dict"]["state"][0]["step"].fill_(9)
    elif problem == "missing":
        source.pop("batch_progress")
    elif problem == "interval":
        source["checkpoint_interval_batches"] = 2
    elif problem == "parent":
        source["lineage"]["checkpoint_sha256"] = "0" * 64
    before, rng = copy.deepcopy(initial.state_dict()), torch.get_rng_state().clone()
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("invalid source caused an update"))
    with pytest.raises(ValueError):
        fit_gnn_candidate(initial, data, budget, lineage, resume=source,
                          checkpoint_interval_batches=0 if problem == "no_opt_in" else 1,
                          on_batch=lambda _: pytest.fail("unexpected save"), on_epoch=lambda _: pytest.fail("unexpected epoch"))
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(v, before[k]) for k, v in initial.state_dict().items())


@pytest.mark.parametrize("interval,missing_callback", [(True, False), (-1, False), (1.5, False), (1, True)])
def test_invalid_batch_configuration_does_not_start_training(tmp_path, monkeypatch, interval, missing_callback):
    initial, data, budget, lineage, _, _ = prepared(tmp_path)
    budget["epochs"] = 2
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("unexpected update"))
    with pytest.raises(ValueError):
        fit_gnn_candidate(initial, data, budget, lineage, checkpoint_interval_batches=interval,
                          on_batch=None if missing_callback else lambda _: None, on_epoch=lambda _: None)


def test_patience_exhausted_final_state_restores_selected_weights(tmp_path):
    initial, data, budget, lineage, _, _ = prepared(tmp_path)
    budget.update(epochs=2, patience=1, lr=1e-30)
    baseline, restored = copy.deepcopy(initial), copy.deepcopy(initial)
    epochs = []
    expected = fit_gnn_candidate(baseline, data, budget, lineage, checkpoint_interval_batches=1,
                                on_batch=lambda _: None, on_epoch=epochs.append)
    assert expected.best_epoch == 1 and epochs[-1]["completed_epoch"] == 2

    def no_training(point):
        assert "_batch" not in point

    actual = fit_gnn_candidate(restored, data, budget, lineage, resume=epochs[-1], checkpoint_interval_batches=1,
                              on_batch=lambda _: pytest.fail("unexpected update"), on_epoch=lambda _: pytest.fail("unexpected epoch"),
                              check=no_training)
    assert actual.best_epoch == 1 and actual.history == expected.history
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in baseline.state_dict().items())
