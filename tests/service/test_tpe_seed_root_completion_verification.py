"""Owned root proof success and hard exits consume one protected opportunity."""

import copy
import json
import os

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_seed_root_completion_verification as verification
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import OrderConflictError, ReadOnlyRunRepository
from dsnnml.service.tpe_seed_root_completion import complete_seeded_root_run
from dsnnml.service.tpe_seed_root_publication_settlement import ROOT_PUBLICATION_SETTLEMENT_FIELD
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_completion_verification import _CancelAtProof, _paused_proof
from tests.service.test_tpe_seed_root_completion import published_root


def _no_training(context):
    import torch

    from dsnnml.service.tpe_seed_root_completion_verification import _root_completion_proof_worker

    def forbidden(*args, **kwargs):
        raise AssertionError("root proof trained or exported")
    torch.optim.Adam.step = torch.onnx.export = forbidden
    return _root_completion_proof_worker(context)


def _crash(context):
    os._exit(85)


def _unconfirmed(context):
    from dsnnml.service import tpe_seed_root_completion_verification as module

    publish = module._publish

    def stop(path, value):
        publish(path, value)
        if path.name == "seeded-tpe-root-completion-proof.json":
            os._exit(85)
    module._publish = stop
    return _no_training(context)


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned root verification")
@pytest.mark.parametrize("mode", ["success", "crash", "unconfirmed", "cancel", "timeout"])
def test_root_owned_completion_proof_consumes_once(tmp_path, monkeypatch, mode):
    repository = published_root(tmp_path, monkeypatch)
    root = tmp_path / "run"
    original = repository.get_run("run")
    files = _files(root)
    bill = original[ROOT_PUBLICATION_SETTLEMENT_FIELD]
    _forbid_writes(monkeypatch)
    monkeypatch.setattr(verification, "_root_completion_proof_worker",
                        {"success": _no_training, "crash": _crash, "unconfirmed": _unconfirmed,
                         "cancel": _paused_proof, "timeout": _paused_proof}[mode])
    if mode == "timeout":
        def shorter(**kwargs):
            return NodeProcessExecutor(**{**kwargs, "timeout_seconds": 15})
        monkeypatch.setattr(verification, "NodeProcessExecutor", shorter)
    token = _CancelAtProof(root / "test-completion-proof-paused") if mode == "cancel" else None
    if mode == "success":
        result = verification.execute_owned_root_completion_verification(repository, tmp_path, "run")
        report = result["settlement"]
        assert result["evidence"]["version"] == "seeded-tpe-root-completion-evidence-v1"
        assert result["evidence"]["acceptance"]["status"] == "failed"
        assert not result["run_success_authorized"]
    else:
        with pytest.raises(CancellationRequested if mode == "cancel" else NodeExecutionError) as error:
            verification.execute_owned_root_completion_verification(repository, tmp_path, "run", cancellation_token=token)
        report = error.value.seeded_root_completion_verification
    assert report["phase"] == {"success": "verified", "crash": "verification_stopped", "unconfirmed": "proof_unconfirmed",
                               "cancel": "verification_stopped", "timeout": "verification_stopped"}[mode]
    assert report["settlement_performed"] and not report["run_success_authorized"]
    assert report["charged_seconds"] == bill["charged_seconds"] + report["elapsed_seconds_upper_bound"]
    assert report["remaining_seconds"] == max(0., bill["remaining_seconds"] - report["elapsed_seconds_upper_bound"])
    assert report["reserved_epochs"] == 8 and report["elapsed_seconds_upper_bound"] > 0
    assert bool(report["proof_sha256"]) == (mode in {"success", "unconfirmed"})
    stop = json.loads((root / "seeded-tpe-root-completion-exit.json").read_bytes())
    assert stop["stopped"]["timed_out"] == (mode == "timeout")
    assert report["elapsed_seconds_upper_bound"] >= stop["stopped"]["elapsed_seconds"]
    if mode in {"cancel", "timeout"}:
        assert (root / "test-completion-proof-paused").exists()
    current = repository.get_run("run")
    assert current == {**original, verification.ROOT_VERIFICATION_FIELD: report}
    after = _files(root)
    assert all(after[key] == value for key, value in files.items())
    with pytest.raises(OrderConflictError):
        verification.execute_owned_root_completion_verification(repository, tmp_path, "run")
    assert repository.get_run("run") == current and _files(root) == after
    reader = ReadOnlyRunRepository(repository.db_path)
    if mode != "success":
        with pytest.raises(ValueError, match="committed verified"):
            complete_seeded_root_run(repository, tmp_path, "run")
        with pytest.raises(ValueError, match="committed verified"):
            verification.inspect_root_completion_verification(reader, tmp_path, "run")
        assert _files(root) == after and repository.get_run("run") == current
        return
    rng = torch.get_rng_state().clone()
    inspected = verification.inspect_root_completion_verification(reader, tmp_path, "run")
    assert inspected == result
    assert _files(root) == after and repository.get_run("run") == current
    assert torch.equal(rng, torch.get_rng_state())
    token = CancellationToken()
    token.request("cancel root verified proof observation")
    with pytest.raises(CancellationRequested):
        verification.inspect_root_completion_verification(reader, tmp_path, "run", cancellation_token=token)
    forged = copy.deepcopy(current)
    forged[verification.ROOT_VERIFICATION_FIELD]["remaining_seconds"] += 1
    with repository._connect() as connection:
        repository._upsert_run(connection, forged)
    with pytest.raises(ValueError, match="accounting"):
        verification.inspect_root_completion_verification(reader, tmp_path, "run")
    assert repository.get_run("run") == forged and _files(root) == after
    with repository._connect() as connection:
        repository._upsert_run(connection, current)
    proof_path = root / "seeded-tpe-root-completion-proof.json"
    proof_raw = proof_path.read_bytes()
    proof = json.loads(proof_raw)
    proof["evidence"]["acceptance"]["status"] = "passed"
    proof_path.write_text(json.dumps(proof), encoding="utf-8")
    forged = copy.deepcopy(current)
    forged[verification.ROOT_VERIFICATION_FIELD]["proof_sha256"] = verification._digest(proof)
    with repository._connect() as connection:
        repository._upsert_run(connection, forged)
    changed = _files(root)
    with pytest.raises(ValueError, match="current numerical evidence"):
        verification.inspect_root_completion_verification(reader, tmp_path, "run")
    assert _files(root) == changed and repository.get_run("run") == forged
    proof_path.write_bytes(proof_raw)
    with repository._connect() as connection:
        repository._upsert_run(connection, current)
    model = root / "onnx/blackbox_step.onnx"
    model.write_bytes(model.read_bytes() + b"changed after verification")
    changed = _files(root)
    with pytest.raises(ValueError, match="published artifact"):
        verification.inspect_root_completion_verification(reader, tmp_path, "run")
    assert _files(root) == changed and repository.get_run("run") == current


@pytest.mark.skipif(os.name != "nt", reason="Actual owned stop callback failure")
def test_root_proof_stop_write_failure_never_fabricates_settlement(tmp_path, monkeypatch):
    from dsnnml.service import tpe_seed_completion_verification as shared

    repository = published_root(tmp_path, monkeypatch)
    root = tmp_path / "run"
    files = _files(root)
    _forbid_writes(monkeypatch)
    monkeypatch.setattr(verification, "_root_completion_proof_worker", _crash)
    publish = shared._publish
    attempts = []

    def fail_stop(path, value):
        if path.name == "seeded-tpe-root-completion-exit.json":
            attempts.append(path)
            raise OSError("injected root stop receipt failure")
        return publish(path, value)
    monkeypatch.setattr(shared, "_publish", fail_stop)
    with pytest.raises((OSError, NodeExecutionError)) as failure:
        verification.execute_owned_root_completion_verification(repository, tmp_path, "run")
    assert "exitcode=85" in str(failure.value)
    assert "injected root stop receipt failure" in str(failure.value.__cause__.exit_evidence_error)
    assert len(attempts) == 1
    assert not hasattr(failure.value, "seeded_root_completion_verification")
    current = repository.get_run("run")
    assert current["status"] == "running"
    assert current[verification.ROOT_VERIFICATION_FIELD]["phase"] == "verifying"
    assert not (root / "seeded-tpe-root-completion-exit.json").exists()
    assert not (root / "seeded-tpe-root-completion-proof.json").exists()
    after = _files(root)
    assert all(after[key] == value for key, value in files.items())
    with pytest.raises(OrderConflictError):
        verification.execute_owned_root_completion_verification(repository, tmp_path, "run")
    with pytest.raises(ValueError):
        complete_seeded_root_run(repository, tmp_path, "run")
    assert repository.get_run("run") == current and _files(root) == after
