"""Small CPU kernel tests; not public Joint candidate submission acceptance."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import onnx  # noqa: F401 -- known Windows native import order, before data imports
import pytest
import torch

from dsnnml.training.joint_candidate import NORMALIZATION, SCHEMA, fit_joint_candidate
from dsnnml.training.joint_candidate_identity import joint_training_evidence
from dsnnml.training.joint_temporal import fit_joint_temporal
from dsnnml.training.temporal_candidate_resume import cpu_copy, parent_identity
from tests.training.test_temporal_field_training import dataset


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    data = dataset(tmp_path_factory.mktemp("joint-candidate"))
    params = {"field_variables": ["pressure"], "point_ids": ["a", "b", "c"], "sequence_length": 3,
        "hidden_dims": [4, 3], "decoder_hidden": 4, "n_modes": 2, "epochs": 2, "batch_size": 7, "dropout": .2}
    parent = fit_joint_temporal(data, params)
    changed = replace(data, snapshots=np.array(data.snapshots * 1.1 + .02, dtype=np.float32))
    return parent, joint_training_evidence(data), changed, data


@pytest.fixture(scope="module")
def trained(case):
    parent, evidence, changed, _ = case
    saved = []
    result = fit_joint_candidate(parent, evidence, changed, epochs=3, batch_size=7,
        seed=19, candidate_id="candidate-a", on_epoch=saved.append)
    return result, saved


def same_state(left, right):
    assert set(left) == set(right)
    for key, value in left.items():
        torch.testing.assert_close(value, right[key], rtol=0, atol=0)


def test_inherits_both_networks_freezes_buffers_and_uses_new_shared_adam(case, monkeypatch):
    parent, evidence, data, _ = case
    before = cpu_copy(parent.model.state_dict())
    descriptor = deepcopy((parent.pod_report, evidence, parent.history))
    rng, seen, saved = torch.get_rng_state().clone(), [], []
    original = torch.optim.Adam.__init__

    def capture(optimizer, params, *args, **kwargs):
        values = list(params)
        assert len(values) == len(list(parent.model.parameters()))
        for inherited, source in zip(values, parent.model.parameters()):
            torch.testing.assert_close(inherited, source, rtol=0, atol=0)
            assert inherited.data_ptr() != source.data_ptr()
        original(optimizer, values, *args, **kwargs)
        assert not optimizer.state  # No parent's optimization history inherited.
        seen.append(optimizer)

    monkeypatch.setattr(torch.optim.Adam, "__init__", capture)
    monkeypatch.setattr(type(parent.model.pod), "fit", lambda *a, **k: pytest.fail("POD refit"))
    result = fit_joint_candidate(parent, evidence, data, epochs=2, batch_size=7,
        candidate_id="candidate-a", on_epoch=saved.append)
    assert len(seen) == 1 and result.normalization_policy == NORMALIZATION
    assert result.parent_identity == parent_identity(parent, evidence)
    assert all(value > 0 for value in result.parameter_update_l2.values())
    same_state(before, parent.model.state_dict())
    assert descriptor == (parent.pod_report, evidence, parent.history)
    assert torch.equal(rng, torch.get_rng_state()) and not result.model.training
    same_state(dict(parent.model.named_buffers()), dict(result.model.named_buffers()))
    for prefix in ("network", "residual_decoder"):
        expected = sum(float((p.detach() - before[key]).double().square().sum())
            for key, p in result.model.named_parameters() if key.startswith(prefix + ".")) ** .5
        assert result.parameter_update_l2[prefix] == expected
    assert saved[0]["schema"] == SCHEMA
    assert all(state["step"].item() == 4 for state in saved[0]["optimizer_state_dict"]["state"].values())
    # Validation uses physical fields / the frozen parent scale, including a tail batch.
    selected = deepcopy(result.model)
    selected.load_state_dict(saved[0]["model_state_dict"])
    fields = torch.from_numpy(np.array(data.flat_fields, copy=True))
    with torch.no_grad():
        errors = [float(((selected(fields[w].flatten().unsqueeze(0)) - fields[t])
                         / selected.field_scale).square().mean()) for w, t in data.plans["validation"]]
    assert saved[0]["history"][0]["val_loss"] == pytest.approx(sum(errors) / len(errors), rel=1e-6)


def test_exact_resume_includes_dropout_tail_batches_and_final_epoch(case, trained, monkeypatch):
    parent, evidence, data, _ = case
    full, saved = trained
    monkeypatch.setattr(type(parent.model.pod), "fit", lambda *a, **k: pytest.fail("POD refit"))
    rng = torch.get_rng_state().clone()
    for snapshot in (saved[0], saved[-1]):
        carried, events = [], []
        resumed = fit_joint_candidate(parent, evidence, data, epochs=3, batch_size=7, seed=19,
            candidate_id="candidate-a", resume=snapshot, on_resume=carried.append, check=events.append)
        assert resumed.history == full.history and resumed.best_epoch == full.best_epoch
        assert resumed.parameter_update_l2 == full.parameter_update_l2
        assert resumed.resumed_from_epoch == snapshot["completed_epoch"]
        same_state(resumed.model.state_dict(), full.model.state_dict())
        assert len(carried) == 1 and carried[0] is not snapshot
        if snapshot is saved[-1]:
            assert "joint_candidate_train_batch" not in events
            assert "joint_candidate_validation_batch" not in events
    assert torch.equal(rng, torch.get_rng_state())


def test_test_segment_does_not_select_weights(case, trained):
    parent, evidence, data, _ = case
    fields = np.array(data.snapshots, copy=True)
    fields[data.plans["test"].start:] += 100
    result = fit_joint_candidate(parent, evidence, replace(data, snapshots=fields),
        epochs=3, batch_size=7, seed=19)
    assert result.history == trained[0].history and result.best_epoch == trained[0].best_epoch
    same_state(result.model.state_dict(), trained[0].model.state_dict())
    assert result.dataset_fingerprint != trained[0].dataset_fingerprint


@pytest.mark.parametrize("fault", ["ordinary_schema", "temporal_schema", "id", "parent", "data", "budget",
    "normalization", "loss", "extra", "missing", "epoch", "history", "best", "current_decoder",
    "best_decoder", "pod", "field_scale", "coefficient_mean", "adam_missing_decoder", "adam_step_decoder",
    "adam_moment_decoder", "adam_group", "sampler", "rng", "cuda_state"])
def test_rejects_corrupt_or_foreign_candidate_progress(case, trained, fault):
    parent, evidence, data, _ = case
    state = deepcopy(trained[1][0])
    if fault.endswith("schema"):
        state["schema"] = "joint-temporal-epoch-v1" if fault == "ordinary_schema" else "temporal-candidate-epoch-v1"
    elif fault in {"id", "parent", "data", "budget", "normalization", "loss"}:
        key = {"id": "candidate_id", "parent": "parent_identity", "data": "dataset_fingerprint",
            "normalization": "normalization_policy"}.get(fault, fault)
        state["context"][key] = "wrong"
    elif fault == "extra":
        state["extra"] = 1
    elif fault == "missing":
        del state["sampler_state"]
    elif fault == "epoch":
        state["completed_epoch"] = True
    elif fault == "history":
        state["history"][0]["val_loss"] = float("nan")
    elif fault == "best":
        state["best_epoch"] = 2
    elif fault in {"current_decoder", "best_decoder"}:
        key = "model_state_dict" if fault == "current_decoder" else "best_state_dict"
        state[key]["residual_decoder.2.weight"].fill_(float("nan"))
    elif fault in {"pod", "field_scale", "coefficient_mean"}:
        key = {"pod": "pod.basis", "field_scale": "field_scale", "coefficient_mean": "network.input_mean"}[fault]
        state["model_state_dict"][key].add_(1)
    elif fault.startswith("adam_"):
        adam = state["optimizer_state_dict"]
        last = max(adam["state"])
        if fault == "adam_missing_decoder":
            del adam["state"][last]
        elif fault == "adam_step_decoder":
            adam["state"][last]["step"].add_(1)
        elif fault == "adam_moment_decoder":
            adam["state"][last]["exp_avg_sq"].fill_(-1)
        else:
            adam["param_groups"][0]["lr"] = .5
    elif fault == "sampler":
        state["sampler_state"] = torch.Generator().manual_seed(1).get_state()
    elif fault == "rng":
        state["torch_rng_state"] = torch.zeros(1)
    else:
        state["cuda_rng_state"] = torch.get_rng_state()
    rng = torch.get_rng_state().clone()
    before = cpu_copy(parent.model.state_dict())
    with pytest.raises(ValueError):
        fit_joint_candidate(parent, evidence, data, epochs=3, batch_size=7, seed=19,
            candidate_id="candidate-a", resume=state)
    same_state(before, parent.model.state_dict())
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("point", ["joint_candidate_initialized", "joint_candidate_train_batch",
    "joint_candidate_validation_batch", "joint_candidate_epoch_complete"])
def test_cancel_leaves_parent_and_rng_unchanged(case, point):
    parent, evidence, data, _ = case
    before, rng = cpu_copy(parent.model.state_dict()), torch.get_rng_state().clone()
    saved = []

    def cancel(actual):
        if actual == point:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        fit_joint_candidate(parent, evidence, data, epochs=2, candidate_id="candidate-a",
            on_epoch=saved.append, check=cancel)
    assert len(saved) == (1 if point == "joint_candidate_epoch_complete" else 0)
    same_state(before, parent.model.state_dict())
    assert torch.equal(rng, torch.get_rng_state())


def test_callback_mutation_does_not_change_live_training(case, trained):
    parent, evidence, data, _ = case

    def mutate(snapshot):
        snapshot["context"]["candidate_id"] = "mutated"
        snapshot["model_state_dict"]["residual_decoder.2.weight"].fill_(123)
        snapshot["history"].clear()

    result = fit_joint_candidate(parent, evidence, data, epochs=3, batch_size=7, seed=19,
        candidate_id="candidate-a", on_epoch=mutate)
    assert result.history == trained[0].history
    same_state(result.model.state_dict(), trained[0].model.state_dict())


def test_rejects_identical_training_observations_before_adam(case, monkeypatch):
    parent, evidence, _, original = case
    monkeypatch.setattr(torch.optim.Adam, "__init__", lambda *a, **k: pytest.fail("Adam constructed"))
    with pytest.raises(ValueError, match="different actual training"):
        fit_joint_candidate(parent, evidence, original)


def test_saved_epoch_roundtrip_and_retry_of_retry(case, trained, tmp_path):
    from dsnnml.service.parent_snapshot import decode_snapshot_bytes

    parent, evidence, data, _ = case
    path = tmp_path / "candidate-epoch.pt"
    torch.save(trained[1][0], path)
    restored = decode_snapshot_bytes(path.read_bytes())
    saved = []
    fit_joint_candidate(parent, evidence, data, epochs=3, batch_size=7, seed=19,
        candidate_id="candidate-a", resume=restored, on_epoch=saved.append)
    assert [state["completed_epoch"] for state in saved] == [2, 3]
    result = fit_joint_candidate(parent, evidence, data, epochs=3, batch_size=7, seed=19,
        candidate_id="candidate-a", resume=saved[0])
    assert result.resumed_from_epoch == 2 and result.history == trained[0].history
    same_state(result.model.state_dict(), trained[0].model.state_dict())
    # Test serialization only: production own/direct-Run storage is still pending.


@pytest.mark.parametrize("change", ["network", "decoder", "data", "budget", "candidate_id"])
def test_actual_inputs_cannot_change_on_resume(case, trained, change):
    parent, evidence, data, _ = case
    parent = deepcopy(parent)
    kwargs = {"epochs": 3, "batch_size": 7, "seed": 19, "candidate_id": "candidate-a"}
    if change in {"network", "decoder"}:
        branch = parent.model.network if change == "network" else parent.model.residual_decoder
        with torch.no_grad():
            next(branch.parameters()).add_(.01)
    elif change == "data":
        data = replace(data, snapshots=np.array(data.snapshots + .01, dtype=np.float32))
    elif change == "budget":
        kwargs["epochs"] = 4
    else:
        kwargs["candidate_id"] = "candidate-b"
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match="identity/configuration"):
        fit_joint_candidate(parent, evidence, data, resume=trained[1][0], **kwargs)
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("callback", ["on_epoch", "on_resume"])
def test_callback_failure_can_resume_its_detached_checkpoint(case, trained, callback):
    parent, evidence, data, _ = case
    saved = []
    rng, before = torch.get_rng_state().clone(), cpu_copy(parent.model.state_dict())

    def stop(snapshot):
        saved.append(snapshot)
        raise RuntimeError("checkpoint callback stopped")

    kwargs = {"epochs": 3, "batch_size": 7, "seed": 19, "candidate_id": "candidate-a"}
    extra = {callback: stop}
    if callback == "on_resume":
        extra["resume"] = trained[1][0]
    with pytest.raises(RuntimeError, match="checkpoint callback stopped"):
        fit_joint_candidate(parent, evidence, data, **kwargs, **extra)
    assert len(saved) == 1 and torch.equal(rng, torch.get_rng_state())
    result = fit_joint_candidate(parent, evidence, data, resume=saved[0], **kwargs)
    assert result.history == trained[0].history
    same_state(result.model.state_dict(), trained[0].model.state_dict())
    same_state(before, parent.model.state_dict())


@pytest.mark.parametrize("kwargs", [{"epochs": True}, {"epochs": 257}, {"epochs": 0},
    {"batch_size": 1025}, {"batch_size": 0}, {"batch_size": 1.5}, {"lr": True}, {"lr": 0},
    {"lr": float("nan")}, {"lr": 2}, {"seed": -1}, {"seed": 2**32}, {"seed": False},
    {"device": "cuda:0"}, {"device": "meta"}, {"candidate_id": "../other"},
    {"on_epoch": lambda _: None}, {"on_resume": lambda _: None}, {"resume": {}}])
def test_invalid_budget_rejected_without_parent_or_training(kwargs, monkeypatch):
    monkeypatch.setattr(torch.optim.Adam, "__init__", lambda *a, **k: pytest.fail("Adam constructed"))
    with pytest.raises(ValueError):
        fit_joint_candidate(None, None, None, **kwargs)
