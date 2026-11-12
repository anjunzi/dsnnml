import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_execution import execute_cnn_field
from tests.service.test_cnn_resume import _context, _data, _Interrupt
from tests.service.test_cnn_search import spec


def make_context(root, data, source="", device="cpu"):
    return _context(root, data, source=source, device=device, parameters={"epochs": 2, "hpo": spec()})


def state_path(root):
    return next((root / "hpo").glob("*/search-state.json"))


def read_state(root):
    return json.loads(state_path(root).read_text(encoding="utf-8"))


def interrupt(ctx, point="hpo_after_trial"):
    ctx.cancellation_token = _Interrupt(point, 1)
    with pytest.raises(CancellationRequested):
        execute_cnn_field(ctx)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_retry_reuses_completed_candidate_without_optimizer_steps(tmp_path, monkeypatch, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    data = _data(tmp_path / "data.npz")
    first = make_context(tmp_path / "first", data, device=device)
    interrupt(first)
    before = state_path(tmp_path / "first").read_bytes()
    steps = []
    original = torch.optim.Adam.step

    def step(self, *args, **kwargs):
        steps.append(True)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", step)
    second = make_context(tmp_path / "second", data, "first", device=device)
    result = execute_cnn_field(second)
    summary = result.outputs["summary"]
    assert len(steps) == 6  # Only trial 2: two epochs, three batches each.
    assert summary["resume_status"] == "search_resumed"
    assert summary["resumed_trials"] == 1 and summary["resume_source_job_id"] == "first"
    assert summary["search_budget"]["reserved_epochs"] == 4
    assert summary["search_budget"]["prior_elapsed_seconds"] == json.loads(before)["elapsed_seconds_total"]
    assert state_path(tmp_path / "first").read_bytes() == before
    assert read_state(tmp_path / "second")["elapsed_seconds_total"] > json.loads(before)["elapsed_seconds_total"]
    assert read_state(tmp_path / "second")["resumed_trials"] == 1


def test_continuous_retry_carries_budget_and_owns_checkpoint_copies(tmp_path, monkeypatch):
    data = _data(tmp_path / "data.npz")
    first = make_context(tmp_path / "first", data)
    interrupt(first)
    second = make_context(tmp_path / "second", data, "first")
    interrupt(second, "hpo_before_selected_delivery")
    second_state = read_state(tmp_path / "second")
    assert len(second_state["trials"]) == 2 and second_state["reserved_epochs"] == 4
    # Original source loss cannot invalidate the new Run's owned copies.
    first_pointer = read_state(tmp_path / "first")["trials"][0]["checkpoint_pointer"]
    original = state_path(tmp_path / "first").parent / first_pointer["path"]
    original.unlink()
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **kw: pytest.fail("completed candidates retrained"))
    result = execute_cnn_field(make_context(tmp_path / "third", data, "second"))
    assert result.outputs["summary"]["resumed_trials"] == 2
    assert result.outputs["summary"]["search_budget"]["prior_elapsed_seconds"] == second_state["elapsed_seconds_total"]
    assert result.outputs["summary"]["search_budget"]["reserved_epochs"] == 4


@pytest.mark.parametrize("change", ["hard_exit", "old_schema", "elapsed_nan", "elapsed_negative",
                                   "elapsed_exhausted", "epochs_exhausted", "epochs_understated",
                                   "order", "metric", "pointer", "checkpoint", "environment",
                                   "platform_identity", "old_identity_contract", "ambiguous"])
def test_invalid_source_fails_without_training_or_delivery(tmp_path, monkeypatch, change):
    data = _data(tmp_path / "data.npz")
    interrupt(make_context(tmp_path / "first", data))
    path = state_path(tmp_path / "first")
    state = read_state(tmp_path / "first")
    if change == "hard_exit":
        state["phase"] = "trial_running"
    elif change == "old_schema":
        state["schema_version"] = "1.0"
    elif change.startswith("elapsed_"):
        state["elapsed_seconds_total"] = {"elapsed_nan": float("nan"), "elapsed_negative": -1,
                                           "elapsed_exhausted": 121}[change]
        state["elapsed_seconds_observed"] = state["elapsed_seconds_total"]
    elif change.startswith("epochs_"):
        state["reserved_epochs"] = 256 if change == "epochs_exhausted" else 0
    elif change == "order":
        state["trials"][0]["trial"] = 2
    elif change == "metric":
        state["trials"][0]["best_val_loss"] += 1
    elif change == "pointer":
        state["trials"][0]["checkpoint_pointer"]["path"] = "../../external.json"
    elif change == "checkpoint":
        pointer = state["trials"][0]["checkpoint_pointer"]
        (path.parent / pointer["path"]).parent.joinpath(pointer["manifest"]["checkpoint_file"]).write_bytes(b"bad")
    elif change == "environment":
        state["search_identity"]["python"] = "incompatible"
    elif change == "platform_identity":
        state["search_identity"]["platform"] = {"contract": "untrusted-platform"}
    elif change == "old_identity_contract":
        state["search_identity"]["contract"] = "cnn-search-resume-v1"
    else:
        (path.parent.parent / ("a" * 32)).mkdir()
    path.write_text(json.dumps(state), encoding="utf-8")
    source_before = path.read_bytes()
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **kw: pytest.fail("invalid source trained"))
    monkeypatch.setattr(torch.onnx, "export", lambda *a, **kw: pytest.fail("invalid source exported"))
    with pytest.raises((ValueError, TimeoutError)):
        execute_cnn_field(make_context(tmp_path / "second", data, "first"))
    assert path.read_bytes() == source_before
    assert not (tmp_path / "second/card.json").exists()


def test_changed_dataset_rejected_even_without_declared_checksum(tmp_path):
    data = _data(tmp_path / "data.npz")
    first = make_context(tmp_path / "first", data)
    first.inputs["training_data"] = replace(first.inputs["training_data"], checksum="")
    interrupt(first)
    data.write_bytes(data.read_bytes() + b"changed bytes")
    second = make_context(tmp_path / "second", data, "first")
    second.inputs["training_data"] = replace(second.inputs["training_data"], checksum="")
    with pytest.raises(ValueError, match="identity mismatch"):
        execute_cnn_field(second)


def test_unfinished_trial_reservation_is_not_refunded(tmp_path):
    data = _data(tmp_path / "data.npz")
    interrupt(make_context(tmp_path / "first", data), "cnn_train_batch")
    assert read_state(tmp_path / "first")["reserved_epochs"] == 2
    assert not read_state(tmp_path / "first")["trials"]
    result = execute_cnn_field(make_context(tmp_path / "second", data, "first"))
    assert result.outputs["summary"]["search_budget"]["reserved_epochs"] == 6


def test_missing_source_journal_is_not_a_fresh_budget(tmp_path):
    data = _data(tmp_path / "data.npz")
    (tmp_path / "first").mkdir()
    with pytest.raises(ValueError, match="no budget journal"):
        execute_cnn_field(make_context(tmp_path / "second", data, "first"))
    assert read_state(tmp_path / "second")["recovery_ready"] is False
    with pytest.raises(ValueError, match="no trusted budget record"):
        execute_cnn_field(make_context(tmp_path / "third", data, "second"))


def test_timeout_source_cannot_receive_budget_again(tmp_path):
    data = _data(tmp_path / "data.npz")
    interrupt(make_context(tmp_path / "first", data))
    state = read_state(tmp_path / "first")
    state.update(phase="failed", error={"type": "TimeoutError", "message": "budget exhausted"})
    state_path(tmp_path / "first").write_text(json.dumps(state), encoding="utf-8")
    for name, source in (("second", "first"), ("third", "second")):
        with pytest.raises(TimeoutError, match="budget already exhausted"):
            execute_cnn_field(make_context(tmp_path / name, data, source))
        assert not read_state(tmp_path / name)["trials"]


def test_rehashed_invalid_payload_is_not_retrained(tmp_path, monkeypatch):
    import hashlib

    data = _data(tmp_path / "data.npz")
    interrupt(make_context(tmp_path / "first", data))
    state = read_state(tmp_path / "first")
    snapshot = state["trials"][0]["checkpoint_pointer"]
    pointer = state_path(tmp_path / "first").parent / snapshot["path"]
    checkpoint = pointer.parent / snapshot["manifest"]["checkpoint_file"]
    payload = torch.load(checkpoint, weights_only=True)
    payload["best_val_loss"] = float("nan")
    torch.save(payload, checkpoint)
    snapshot["manifest"].update(size_bytes=checkpoint.stat().st_size,
                                sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    pointer.write_text(json.dumps(snapshot["manifest"]), encoding="utf-8")
    snapshot.update(size_bytes=pointer.stat().st_size, sha256=hashlib.sha256(pointer.read_bytes()).hexdigest())
    state_path(tmp_path / "first").write_text(json.dumps(state), encoding="utf-8")
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **kw: pytest.fail("invalid checkpoint retrained"))
    with pytest.raises(ValueError, match="retraining is forbidden"):
        execute_cnn_field(make_context(tmp_path / "second", data, "first"))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_api_completed_search_without_stop_receipt_refuses_retry(tmp_path_factory, monkeypatch, device):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from dsnnml.service.order_repository import ProductionOrderRepository
    from tests.service.test_cnn_api import _dataset, _request, _wait

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    # Nested checkpoints approach legacy Windows MAX_PATH with pytest's test name.
    tmp_path = tmp_path_factory.mktemp("hr")
    data = tmp_path / "data.npz"
    _dataset(data)
    body = _request(data)
    body["device"] = device
    body["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"] = spec()
    original = ProductionOrderRepository.upsert_run
    # New executions can now persist terminal receipts. Exercise the real file
    # failure window instead of treating every completed source as unsealed.
    original_open = Path.open
    def deny_receipt(path, mode='r', *args, **kwargs):
        if path.name == 'supervised-exit.json' and mode == 'x':
            raise OSError('injected terminal receipt persistence failure')
        return original_open(path, mode, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', deny_receipt)
    failed = []

    def fail_commit(repository, info):
        if info["status"] == "succeeded" and not failed:
            if sys.platform.startswith('linux'):
                # The Linux guardian is a separate process, so a parent open
                # patch cannot emulate its write failure. Exercise storage loss.
                for receipt in (tmp_path / 'jobs' / info['job_id']).glob('hpo/*/supervised-exit.json'):
                    receipt.unlink()
            failed.append(True)
            raise OSError("injected final HPO Run commit failure")
        return original(repository, info)

    monkeypatch.setattr(ProductionOrderRepository, "upsert_run", fail_commit)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        first = response.json()["job_id"]
        assert _wait(client, first)["status"] == "failed"
        assert failed, "the first Run must reach the injected final commit failure"
        assert client.get(f"/jobs/{first}/model").status_code == 409
        before = state_path(tmp_path / "jobs" / first).read_bytes()
        jobs_before = client.get('/jobs').json()
        preview = client.post(f'/jobs/{first}/retry/validate', json={}).json()
        assert not preview['eligible'] and preview['issues'][0]['code'] == 'HPO_RECOVERY_NOT_READY'
        response = client.post(f"/jobs/{first}/retry", json={"reason": "retry HPO delivery"})
        assert response.status_code == 409 and response.json()['error']['code'] == 'HPO_RECOVERY_NOT_READY'
        assert client.get('/jobs').json() == jobs_before
        assert state_path(tmp_path / "jobs" / first).read_bytes() == before
