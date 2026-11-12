import hashlib
import json

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_execution import execute_cnn_field
from tests.service.test_cnn_resume import _context, _data, _Interrupt
from tests.service.test_cnn_search import spec
from tests.service.test_cnn_search_resume import read_state, state_path


def context(root, data, source="", *, batch=False, device="cpu"):
    parameters = {"epochs": 2, "hpo": spec()}
    if batch:
        parameters["checkpoint_interval_batches"] = 1
    return _context(root, data, source=source, parameters=parameters, device=device)


def stop(ctx, point, occurrence=1):
    ctx.cancellation_token = _Interrupt(point, occurrence)
    with pytest.raises(CancellationRequested):
        execute_cnn_field(ctx)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("batch,point,occurrence,epoch,batches,steps", [
    (False, "cnn_epoch_complete", 1, 1, 0, 9),
    (True, "cnn_batch_checkpoint_complete", 1, 0, 1, 11),
    (True, "cnn_validation_batch", 1, 0, 3, 9),
    (True, "cnn_batch_checkpoint_complete", 4, 1, 1, 8),
])
def test_partial_resume_matches_baseline_and_skips_saved_updates(tmp_path, monkeypatch, device,
                                                              batch, point, occurrence, epoch, batches, steps):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    data = _data(tmp_path / "data.npz")
    baseline = execute_cnn_field(context(tmp_path / "base", data, batch=batch, device=device))
    stop(context(tmp_path / "first", data, batch=batch, device=device), point, occurrence)
    before = state_path(tmp_path / "first").read_bytes()
    active = json.loads(before)["active_checkpoint"]["checkpoint_pointer"]["manifest"]
    assert active["completed_epoch"] == epoch and active.get("completed_batches", 0) == batches
    count = []
    original = torch.optim.Adam.step

    def step(self, *args, **kwargs):
        count.append(True)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", step)
    result = execute_cnn_field(context(tmp_path / "second", data, "first", batch=batch, device=device))
    assert len(count) == steps
    summary = result.outputs["summary"]
    assert summary["resumed_candidate"] == {"trial": 1, "resumed_from_epoch": epoch,
                                             "resumed_from_batch": batches, "replay_reserved_epochs": 1}
    assert summary["search_budget"]["reserved_epochs"] == 5
    assert summary["resumed_trials"] == 0 and summary["resume_status"] == "search_resumed"
    assert summary["hpo"] == baseline.outputs["summary"]["hpo"]
    assert summary["resume_granularity"] == ("candidate_batch" if batches else "candidate_epoch")
    assert state_path(tmp_path / "first").read_bytes() == before
    expected = torch.load(baseline.artifacts["checkpoint"], weights_only=True)
    actual = torch.load(result.artifacts["checkpoint"], weights_only=True)
    for name, tensor in expected["state_dict"].items():
        assert torch.equal(tensor, actual["state_dict"][name])


def test_continuous_partial_retries_preserve_updates_and_charge_replay(tmp_path, monkeypatch):
    data = _data(tmp_path / "data.npz")
    stop(context(tmp_path / "first", data, batch=True), "cnn_batch_checkpoint_complete")
    stop(context(tmp_path / "second", data, "first", batch=True), "cnn_batch_checkpoint_complete")
    second = read_state(tmp_path / "second")
    assert second["active_checkpoint"]["checkpoint_pointer"]["manifest"]["completed_batches"] == 2
    assert second["reserved_epochs"] == 3
    # Only direct-source copies are needed after a second interruption.
    pointer = read_state(tmp_path / "first")["active_checkpoint"]["checkpoint_pointer"]
    (state_path(tmp_path / "first").parent / pointer["path"]).unlink()
    result = execute_cnn_field(context(tmp_path / "third", data, "second", batch=True))
    assert result.outputs["summary"]["resumed_candidate"]["resumed_from_batch"] == 2
    assert result.outputs["summary"]["search_budget"]["reserved_epochs"] == 6


@pytest.mark.parametrize("fault", ["bytes", "payload", "order", "budget", "unlinked", "missing_link"])
def test_invalid_partial_never_trains_or_exports(tmp_path, monkeypatch, fault):
    data = _data(tmp_path / "data.npz")
    stop(context(tmp_path / "first", data, batch=True), "cnn_batch_checkpoint_complete")
    state = read_state(tmp_path / "first")
    snapshot = state["active_checkpoint"]["checkpoint_pointer"]
    pointer = state_path(tmp_path / "first").parent / snapshot["path"]
    checkpoint = pointer.parent / snapshot["manifest"]["checkpoint_file"]
    if fault == "bytes":
        checkpoint.write_bytes(b"broken")
    elif fault == "payload":
        payload = torch.load(checkpoint, weights_only=True)
        payload["batch_progress"]["cursor"] = 1
        torch.save(payload, checkpoint)
        snapshot["manifest"].update(size_bytes=checkpoint.stat().st_size,
                                    sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        pointer.write_text(json.dumps(snapshot["manifest"]), encoding="utf-8")
        snapshot.update(size_bytes=pointer.stat().st_size, sha256=hashlib.sha256(pointer.read_bytes()).hexdigest())
    elif fault == "order":
        state["active_checkpoint"]["trial"] = 2
    elif fault == "budget":
        state["reserved_epochs"] = 256
    elif fault == "unlinked":
        state["active_checkpoint"] = None
    else:
        del state["active_checkpoint"]
    state_path(tmp_path / "first").write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **kw: pytest.fail("invalid partial trained"))
    monkeypatch.setattr(torch.onnx, "export", lambda *a, **kw: pytest.fail("invalid partial exported"))
    with pytest.raises((ValueError, TimeoutError)):
        execute_cnn_field(context(tmp_path / "second", data, "first", batch=True))
    assert not (tmp_path / "second/card.json").exists()
    assert read_state(tmp_path / "second")["recovery_ready"] is False
    with pytest.raises(ValueError, match="no trusted budget record"):
        execute_cnn_field(context(tmp_path / "third", data, "second", batch=True))


def test_completed_unreported_candidate_needs_no_replay_budget(tmp_path, monkeypatch):
    data = _data(tmp_path / "data.npz")
    stop(context(tmp_path / "first", data), "cnn_epoch_complete", 2)
    result = execute_cnn_field(context(tmp_path / "second", data, "first"))
    assert result.outputs["summary"]["resumed_candidate"]["replay_reserved_epochs"] == 0
    assert result.outputs["summary"]["search_budget"]["reserved_epochs"] == 4


def test_progress_write_failure_cannot_authorize_unlinked_checkpoint(tmp_path, monkeypatch):
    from dsnnml.service.cnn_search_journal import SearchJournal

    original = SearchJournal.transition
    errors = []

    def fail_once(self, phase, **updates):
        if updates.get("active_checkpoint") is not None and not errors:
            errors.append(True)
            raise OSError("injected search progress commit failure")
        return original(self, phase, **updates)

    monkeypatch.setattr(SearchJournal, "transition", fail_once)
    data = _data(tmp_path / "data.npz")
    with pytest.raises(OSError, match="progress commit failure"):
        execute_cnn_field(context(tmp_path / "first", data, batch=True))
    assert read_state(tmp_path / "first")["recovery_ready"] is False
    with pytest.raises(ValueError, match="no trusted budget record"):
        execute_cnn_field(context(tmp_path / "second", data, "first", batch=True))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_api_failed_retry_restores_active_candidate(tmp_path_factory, device):
    import os
    from scripts.verify_hpo_partial import verify
    from tests.service.test_cnn_api import _dataset, _request

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    root = tmp_path_factory.mktemp("hp")
    _dataset(root / "data.npz")
    body = _request(root / "data.npz")
    body["device"] = device
    if os.name != 'nt' or device != 'cpu':
        with pytest.raises(ValueError, match='Windows CPU'):
            verify(body, root)
        assert not (root / 'jobs').exists()
        return
    result = verify(body, root)
    assert result["resumed_candidate"]["resumed_from_batch"] > 0
