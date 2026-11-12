"""Zero-step Adam commit ordering and uncertain-save fencing."""

import pytest
import torch

from dsnnml.training.control_checkpoint import restore_control_training_state
from dsnnml.training.control_commit import ControlCommitter
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.training.test_control_checkpoint import identity
from tests.training.test_control_observation import build
from tests.training.test_parameter_control import control


def setup():
    state = control()
    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=state.current)
    return optimizer, ControlCommitter(optimizer, state, state, identity())


def test_save_precedes_live_rate_and_contains_restorable_state():
    optimizer, committer = setup()
    saved = []
    def save(payload):
        assert optimizer.param_groups[0]["lr"] == .01
        restored = restore_control_training_state(payload, control(), identity())
        assert restored.current == .02
        saved.append(payload)
    original = {"completed_epoch": 3, "model_state_dict": {"weight": torch.zeros(1)}}
    state, record = committer.commit(build(), lambda _: .02, original, save)
    assert state.current == optimizer.param_groups[0]["lr"] == .02
    assert record["applied"] is True and saved[0]["control_decision"]["applied"] is False
    assert "control_snapshot" not in original
    assert not optimizer.state  # no optimizer step was executed


@pytest.mark.parametrize("after_save", [False, True])
def test_failed_or_uncertain_save_never_updates_live_rate_or_allows_retry(after_save):
    optimizer, committer = setup()
    saved = []
    def save(payload):
        if after_save:
            saved.append(payload)
        raise OSError("save outcome uncertain")
    with pytest.raises(OSError):
        committer.commit(build(), lambda _: .02, {"completed_epoch": 3}, save)
    assert optimizer.param_groups[0]["lr"] == .01
    with pytest.raises(RuntimeError, match="fenced"):
        committer.commit(build(), lambda _: .02, {"completed_epoch": 3}, save)
    if after_save:
        assert restore_control_training_state(saved[0], control(), identity()).current == .02


def test_optimizer_conflict_fails_before_policy_or_save():
    optimizer, committer = setup()
    optimizer.param_groups[0]["lr"] = .03
    with pytest.raises(ValueError, match="live optimizer"):
        committer.commit(build(), lambda _: pytest.fail("policy called"), {"completed_epoch": 3},
                         lambda _: pytest.fail("save called"))


@pytest.mark.parametrize("write_then_error", [False, True])
def test_real_checkpoint_reopen_without_training(tmp_path, write_then_error):
    # Epoch 3 is synthetic metadata: no training or optimizer step occurs here.
    optimizer, committer = setup()
    root = tmp_path / "in_progress"
    options = dict(component="CNNFieldEncoder", node_id="cnn", execution_fingerprint="a" * 64)
    store = RunCheckpointStore(root, **options)
    weights = {"weight": torch.tensor([1., 2.])}
    def save(payload):
        store.save(payload, completed_epoch=payload["completed_epoch"])
        if write_then_error:
            raise OSError("failure after real checkpoint commit")
    payload = dict(completed_epoch=3, model_state_dict=weights)
    if write_then_error:
        with pytest.raises(OSError):
            committer.commit(build(), lambda _: .02, payload, save)
        assert optimizer.param_groups[0]["lr"] == .01
        with pytest.raises(RuntimeError, match="fenced"):
            _ = committer.state
    else:
        committer.commit(build(), lambda _: .02, payload, save)
        assert optimizer.param_groups[0]["lr"] == .02
    reopened = RunCheckpointStore(root, **options)
    restored, status = reopened.load(root)
    assert status == "restored"
    assert torch.equal(restored["model_state_dict"]["weight"], weights["weight"])
    new_optimizer = torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))], lr=.05)
    resumed = ControlCommitter.from_checkpoint(new_optimizer, restored, control(), identity())
    assert resumed.state.current == new_optimizer.param_groups[0]["lr"] == .02
    assert resumed.state.last_epoch == 3 and not new_optimizer.state
    with pytest.raises(ValueError):
        resumed.commit(build(), lambda _: pytest.fail("duplicate policy"), payload, save)


def test_bad_control_checkpoint_rejected_before_optimizer_load():
    optimizer, _ = setup()
    with pytest.raises(ValueError):
        ControlCommitter.from_checkpoint(optimizer, {}, control(), identity())
    assert optimizer.param_groups[0]["lr"] == .01 and not optimizer.state


@pytest.mark.parametrize("epoch", [0, 1, 2])
def test_warmup_progress_real_store(tmp_path, epoch):
    optimizer, committer = setup()
    root = tmp_path / "warmup"
    store = RunCheckpointStore(root, component="CNNFieldEncoder", node_id="cnn", execution_fingerprint="a" * 64)
    original = {"completed_epoch": epoch, "model_state_dict": {"weight": torch.ones(1)},
                "control_decision": {"untrusted": True}}
    committer.save_progress(original, lambda p: store.save(p, completed_epoch=epoch))
    loaded, status = store.load(root)
    assert status == "restored"
    assert restore_control_training_state(loaded, control(), identity()) == control()
    assert loaded["control_decision"] is None
    assert original["control_decision"] == {"untrusted": True}
    assert "control_snapshot" not in original and not optimizer.state


def test_nondecision_and_final_progress_never_invoke_policy():
    optimizer, committer = setup()
    saved = []
    committer.commit(build(), lambda _: .02, {"completed_epoch": 3}, saved.append)
    committer.save_progress({"completed_epoch": 4}, saved.append)
    assert restore_control_training_state(saved[-1], control(), identity()).last_epoch == 3
    # Synthetic state at the last scheduled decision; still zero optimizer steps.
    final_state = control(last_epoch=7, current=.02)
    final = ControlCommitter(optimizer, final_state, control(), identity())
    final.save_progress({"completed_epoch": 8}, saved.append)
    assert restore_control_training_state(saved[-1], control(), identity()) == final_state
    assert optimizer.param_groups[0]["lr"] == .02 and not optimizer.state


@pytest.mark.parametrize("epoch", [3, 4, 5, 8])
def test_progress_cannot_skip_required_control_decision(epoch):
    _, committer = setup()
    with pytest.raises(ValueError, match="decision is missing"):
        committer.save_progress({"completed_epoch": epoch}, lambda _: pytest.fail("saved incomplete control"))
    assert committer.state == control()  # pre-save rejection does not fence


def test_ordinary_progress_uncertain_save_fences():
    optimizer, committer = setup()
    def failed_save(payload):
        raise OSError("uncertain save")
    with pytest.raises(OSError):
        committer.save_progress({"completed_epoch": 1}, failed_save)
    with pytest.raises(RuntimeError, match="fenced"):
        committer.save_progress({"completed_epoch": 1}, failed_save)
    assert optimizer.param_groups[0]["lr"] == .01


def test_stopped_progress_rejected_without_save():
    _, committer = setup()
    committer.commit(build(), lambda _: None, {"completed_epoch": 3}, lambda _: None)
    with pytest.raises(ValueError, match="stopped control"):
        committer.save_progress({"completed_epoch": 3}, lambda _: pytest.fail("save after stop"))
