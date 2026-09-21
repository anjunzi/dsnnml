import copy
import hashlib
import io
import json
import pickle
import zipfile

import pytest
import torch

from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.lstm_incremental import load_lstm_parent, validate_lstm_parent
from dsnnml.service.lstm_snapshot import model_configuration, window_dataset_fingerprint
from dsnnml.service.parent_snapshot import read_pinned_snapshot
from dsnnml.training.trainer import Trainer, TrainerConfig
from tests.service.test_lstm_snapshot import _loaders, _model, _snapshot


def _parent(tmp_path):
    parent = tmp_path / "parent"
    model, preprocessing, path, payload = _snapshot(parent)
    (parent / "status.json").write_text(json.dumps({"job_id": "parent", "status": "succeeded"}))
    onnx_path = parent / "onnx/blackbox_step.onnx"
    onnx_path.parent.mkdir()
    onnx_path.write_bytes(b"pinned model; execution is checked separately")
    spec = {"parent_job_id": "parent", "reason": "new operating conditions",
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "model_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest()}
    return parent, model, preprocessing, payload, spec


def _hashes(parent):
    return {str(p.relative_to(parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in parent.rglob("*") if p.is_file()}


def _new_data():
    loaders = _loaders()
    for loader in loaders:
        loader.dataset.tensors[0].add_(1)
        loader.dataset.tensors[1].add_(.3)
    return loaders, window_dataset_fingerprint(loaders)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_inherits_exact_parent_before_first_update_with_new_optimizer(tmp_path, device, monkeypatch):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    parent, old_model, preprocessing, payload, spec = _parent(tmp_path)
    before = _hashes(parent)
    candidate = _model().to(device)
    with torch.no_grad():
        candidate.input_mean.zero_()
        candidate.output_std.fill_(10)
    data, fingerprint = _new_data()
    rng = torch.get_rng_state().clone()
    lineage = load_lstm_parent(tmp_path / "child", spec, candidate, preprocessing, fingerprint)
    assert torch.equal(rng, torch.get_rng_state())
    assert lineage["optimizer"] == "new_AdamW" and not lineage["auto_publish"]
    assert lineage["parent_dataset_fingerprint"] == payload["dataset_fingerprint"]
    assert lineage["candidate_dataset_fingerprint"] == fingerprint
    assert all(torch.equal(value.cpu(), payload["state_dict"][key]) for key, value in candidate.state_dict().items())
    actual = candidate(data[0].dataset.tensors[0].to(device)).cpu()
    torch.testing.assert_close(actual, old_model(data[0].dataset.tensors[0]), rtol=1e-4, atol=1e-4)
    steps = []
    original = torch.optim.AdamW.step

    def step(optimizer, *args, **kwargs):
        if not steps:
            assert not optimizer.state
            assert all(torch.equal(value.cpu(), payload["state_dict"][key]) for key, value in candidate.state_dict().items())
        steps.append(1)
        return original(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    result = Trainer(TrainerConfig(epochs=1, lr=1e-4, device=device,
                                  checkpoint_dir=str(tmp_path / "child/checkpoints"), output_variables=["thrust"])).fit(
        candidate, data[0], data[1], data_fingerprint=fingerprint,
    )
    assert steps and result.resumed_from_epoch == 0
    assert any(not torch.equal(value.cpu(), payload["state_dict"][key]) for key, value in candidate.state_dict().items())
    for key in ("input_mean", "input_std", "output_mean", "output_std"):
        assert torch.equal(candidate.state_dict()[key].cpu(), payload["state_dict"][key])
    assert _hashes(parent) == before


@pytest.mark.parametrize("problem", ["same_data", "bad_fingerprint", "missing_fingerprint", "configuration",
                                     "preprocessing", "pinn", "attention", "nan", "missing_weight", "std"])
def test_failed_parent_validation_never_installs_partial_state(tmp_path, problem):
    parent, _, preprocessing, payload, spec = _parent(tmp_path)
    candidate = _model()
    _, fingerprint = _new_data()
    if problem == "same_data":
        fingerprint = payload["dataset_fingerprint"]
    elif problem == "bad_fingerprint":
        fingerprint["sha256"] = "bad"
    elif problem == "missing_fingerprint":
        fingerprint = None
    elif problem == "configuration":
        payload["model_config"]["input_variables"].reverse()
    elif problem == "preprocessing":
        payload["preprocessing"]["stride"] += 1
    elif problem == "pinn":
        preprocessing["pinn_enabled"] = True
    elif problem == "attention":
        payload["model_config"]["attention_enabled"] = True
    elif problem == "nan":
        payload["state_dict"]["input_mean"][0] = float("nan")
    elif problem == "missing_weight":
        payload["state_dict"].pop("output_mean")
    else:
        payload["state_dict"]["output_std"].zero_()
    path = parent / "lstm/lstm_blackbox.pt"
    torch.save(payload, path)
    spec["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    files, rng = _hashes(parent), torch.get_rng_state().clone()
    state = copy.deepcopy(candidate.state_dict())
    with pytest.raises(ValueError):
        load_lstm_parent(tmp_path / "child", spec, candidate, preprocessing, fingerprint)
    assert all(torch.equal(value, state[key]) for key, value in candidate.state_dict().items())
    assert torch.equal(rng, torch.get_rng_state())
    assert _hashes(parent) == files


def test_validation_is_shape_only_and_does_not_require_candidate_allocation(tmp_path):
    _, model, preprocessing, payload, _ = _parent(tmp_path)
    _, fingerprint = _new_data()
    expected = {key: torch.empty_like(value, device="meta") for key, value in model.state_dict().items()}
    state = validate_lstm_parent(payload, model_configuration(model), preprocessing, expected, fingerprint)
    assert state is payload["state_dict"]


@pytest.mark.parametrize("problem", ["status", "status_list", "identity", "checkpoint_hash", "model_hash", "missing", "self", "traversal"])
def test_pinned_reader_rejects_wrong_source_before_decoding(tmp_path, monkeypatch, problem):
    parent, model, preprocessing, _, spec = _parent(tmp_path)
    _, fingerprint = _new_data()
    workspace = tmp_path / "child"
    if problem in {"status", "status_list"}:
        (parent / "status.json").write_text(json.dumps([] if problem == "status_list" else {"job_id": "parent", "status": "failed"}))
    elif problem == "identity":
        spec["parent_job_id"] = "wrong"
    elif problem == "checkpoint_hash":
        spec["checkpoint_sha256"] = "0" * 64
    elif problem == "model_hash":
        spec["model_sha256"] = "0" * 64
    elif problem == "missing":
        (parent / "lstm/lstm_blackbox.pt").unlink()
    elif problem == "self":
        workspace = parent
    else:
        spec["parent_job_id"] = "../parent"
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("untrusted payload decoded"))
    with pytest.raises((ValueError, CandidateParentError)):
        load_lstm_parent(workspace, spec, model, preprocessing, fingerprint)


def test_shared_reader_checks_compressed_expansion_before_torch_load(tmp_path, monkeypatch):
    from dsnnml.service import parent_snapshot

    parent, _, _, _, spec = _parent(tmp_path)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
        output.writestr("large", b"0" * 8192)
    raw = archive.getvalue()
    (parent / "lstm/lstm_blackbox.pt").write_bytes(raw)
    spec["checkpoint_sha256"] = hashlib.sha256(raw).hexdigest()
    monkeypatch.setattr(parent_snapshot, "MAX_SNAPSHOT_BYTES", 512)
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: pytest.fail("oversized archive decoded"))
    with pytest.raises(ValueError, match="expanded"):
        read_pinned_snapshot(parent, spec, "LSTMBlackbox")


def test_reader_uses_restricted_cpu_loading_and_rejects_arbitrary_objects(tmp_path):
    parent, _, _, _, spec = _parent(tmp_path)
    path = parent / "lstm/lstm_blackbox.pt"
    torch.save({"untrusted": object()}, path)
    spec["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(pickle.UnpicklingError):
        read_pinned_snapshot(parent, spec, "LSTMBlackbox")
