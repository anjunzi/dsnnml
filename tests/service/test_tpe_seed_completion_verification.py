"""Owned completion proof consumes once and accounts actual stop, not success."""

import copy
import json
import os
import time

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_seed_completion import VERIFICATION_FIELD, complete_seeded_run
from dsnnml.service.tpe_seed_completion_verification import (
    execute_owned_seeded_completion_verification,
    inspect_seeded_completion_verification,
)
from dsnnml.service.tpe_seed_settlement import PUBLICATION_SETTLEMENT_FIELD
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_completion import published_completion
from tests.service.test_tpe_supervision import _crashed


def _no_training_proof(context):
    import torch

    from dsnnml.service.tpe_seed_completion_verification import _completion_proof_worker

    def forbidden(*args, **kwargs):
        raise AssertionError("completion verification trained or exported")
    torch.optim.Adam.step = torch.onnx.export = forbidden
    return _completion_proof_worker(context)


def _paused_proof(context):
    marker = context.runtime.local_workspace() / "test-completion-proof-paused"
    marker.touch(exist_ok=False)
    until = time.monotonic() + 45
    while time.monotonic() < until:
        context.cancellation_token.raise_if_requested("test_completion_proof_pause")
        time.sleep(.02)
    raise AssertionError("test owner failed to stop paused completion proof")


def _exit_after_proof(context):
    from dsnnml.service import tpe_seed_completion_verification as verification

    publish = verification._publish
    def stop(path, value):
        publish(path, value)
        if path.name == "seeded-tpe-completion-proof.json":
            os._exit(85)
    verification._publish = stop
    return _no_training_proof(context)


class _CancelAtProof(CancellationToken):
    def __init__(self, marker):
        super().__init__()
        self.marker = marker

    @property
    def is_requested(self):
        if self.marker.exists():
            self.request("test cancellation in owned completion verification")
        return super().is_requested


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned CPU completion verification")
@pytest.mark.parametrize("mode", ["success", "crash", "cancel", "timeout", "unconfirmed"])
def test_owned_proof_consumes_and_charges_without_completing_run(tmp_path, monkeypatch, mode):
    repository = published_completion(tmp_path, monkeypatch)
    before = repository.get_run_with_order("child")
    with pytest.raises(ValueError, match="committed verified"):
        inspect_seeded_completion_verification(repository, tmp_path, "child")
    bill = before["run"][PUBLICATION_SETTLEMENT_FIELD]
    root = tmp_path / "child"
    files, source = _files(root), _files(tmp_path / "run")
    monkeypatch.setattr("dsnnml.service.tpe_seed_completion_verification._completion_proof_worker",
                        {"success": _no_training_proof, "crash": _crashed, "cancel": _paused_proof,
                         "timeout": _paused_proof, "unconfirmed": _exit_after_proof}[mode])
    if mode == "timeout":
        def shorter(**kwargs):
            return NodeProcessExecutor(**{**kwargs, "timeout_seconds": 15})
        monkeypatch.setattr("dsnnml.service.tpe_seed_completion_verification.NodeProcessExecutor", shorter)
    token = _CancelAtProof(root / "test-completion-proof-paused") if mode == "cancel" else None
    if mode == "success":
        result = execute_owned_seeded_completion_verification(repository, tmp_path, "child")
        report = result["settlement"]
        assert report["phase"] == "verified" and result["evidence"]["acceptance"]["status"] == "failed"
        assert not result["run_success_authorized"]
        assert json.loads((root / "seeded-tpe-completion-proof.json").read_bytes())["evidence"] == result["evidence"]
    else:
        with pytest.raises(CancellationRequested if mode == "cancel" else NodeExecutionError) as failure:
            execute_owned_seeded_completion_verification(repository, tmp_path, "child", cancellation_token=token)
        report = failure.value.seeded_completion_verification
        assert report["phase"] == ("proof_unconfirmed" if mode == "unconfirmed" else "verification_stopped")
        assert (report["proof_sha256"] is not None) == (mode == "unconfirmed")
        if mode in {"cancel", "timeout"}:
            assert (root / "test-completion-proof-paused").exists()
    run = repository.get_run("child")
    assert run[VERIFICATION_FIELD] == report and run["status"] == "running"
    stop = json.loads((root / "seeded-tpe-completion-exit.json").read_bytes())
    assert stop["stopped"]["timed_out"] == (mode == "timeout")
    assert report["elapsed_seconds_upper_bound"] >= stop["stopped"]["elapsed_seconds"]
    assert report["charged_seconds"] == bill["charged_seconds"] + report["elapsed_seconds_upper_bound"]
    assert report["remaining_seconds"] == max(0., bill["remaining_seconds"] - report["elapsed_seconds_upper_bound"])
    assert report["reserved_epochs"] == 9 and not report["run_success_authorized"]
    current_files = _files(root)
    assert all(current_files[name] == value for name, value in files.items()) and _files(tmp_path / "run") == source
    with pytest.raises(ValueError, match="consumed"):
        execute_owned_seeded_completion_verification(repository, tmp_path, "child")
    if mode != "success":
        with pytest.raises(ValueError, match="owned finalization"):
            complete_seeded_run(repository, tmp_path, "child")
    assert _files(root) == current_files and repository.get_run("child") == run
    reader = ReadOnlyRunRepository(repository.db_path)
    if mode != "success":
        with pytest.raises(ValueError, match="committed verified"):
            inspect_seeded_completion_verification(reader, tmp_path, "child")
        if mode == "unconfirmed":
            # Privileged corrupt fixture: a forged phase cannot overrule exit 85.
            forged = copy.deepcopy(run)
            forged[VERIFICATION_FIELD]["phase"] = "verified"
            with repository._connect() as connection:
                repository._upsert_run(connection, forged)
            with pytest.raises(ValueError, match="did not finish"):
                inspect_seeded_completion_verification(reader, tmp_path, "child")
            assert repository.get_run("child") == forged and _files(root) == current_files
            with repository._connect() as connection:
                repository._upsert_run(connection, run)
    else:
        _forbid_writes(monkeypatch)
        assert inspect_seeded_completion_verification(reader, tmp_path, "child") == result
        assert _files(root) == current_files and repository.get_run("child") == run
        canceled = CancellationToken()
        canceled.request("cancel saved proof inspection")
        with pytest.raises(CancellationRequested):
            inspect_seeded_completion_verification(reader, tmp_path, "child", cancellation_token=canceled)
        forged = copy.deepcopy(run)
        forged[VERIFICATION_FIELD]["remaining_seconds"] += 1
        with repository._connect() as connection:
            repository._upsert_run(connection, forged)
        with pytest.raises(ValueError, match="accounting"):
            inspect_seeded_completion_verification(reader, tmp_path, "child")
        assert repository.get_run("child") == forged and _files(root) == current_files
        with repository._connect() as connection:
            repository._upsert_run(connection, run)
        model = root / "onnx/blackbox_step.onnx"
        model.write_bytes(model.read_bytes() + b"changed after verification")
        changed = _files(root)
        with pytest.raises(ValueError):
            inspect_seeded_completion_verification(reader, tmp_path, "child")
        assert _files(root) == changed and repository.get_run("child") == run


@pytest.mark.parametrize("length", [160, 240, 280])
@pytest.mark.parametrize("mode", ["success", "occupied", "directory", "unconfirmed", "missing", "late", "tampered", "exhausted"])
def test_long_proof_owner_file_settlement(tmp_path, monkeypatch, length, mode):
    """Real file/SQL boundary with synthetic stop/proof, not numerical certification."""
    from dsnnml._paths import io_path
    from dsnnml.service import tpe_seed_completion_verification as module
    from dsnnml.service.tpe_cnn_execution import _Deadline, _publish
    from tests.service.test_tpe_seed_authority import owned
    from tests.service.test_tpe_supervision import simulated_stop

    repository = owned(tmp_path)
    root = tmp_path / ("x" * max(1, length - len(str(tmp_path)) - 1)) / "child"
    io_path(root).mkdir(parents=True)
    bill = dict(charged_seconds=3., remaining_seconds=2. if mode == "exhausted" else 300., reserved_epochs=8)
    with repository._connect() as connection:
        repository._upsert_run(connection, {**repository.get_run("child"), PUBLICATION_SETTLEMENT_FIELD: bill})
    # Isolate the actual owner file/transaction seam; constructor authority is covered separately.
    owner = module._ProofOwner.__new__(module._ProofOwner)
    owner.repository, owner.root = repository, root
    owner.deadline = _Deadline(3600, None)
    monkeypatch.setattr(owner.deadline, "elapsed", lambda: 2.)
    owner.paths = module._paths(root)
    owner.frozen = [repository.get_run_with_order(name) for name in ("run", "child")]
    owner.binding = dict(run_id="child", authority_sha256=module._digest(owner.frozen))
    owner.claim = module._claim(owner.binding)
    owner.actual = [owner.frozen[0], {**owner.frozen[1], "run": {**owner.frozen[1]["run"], VERIFICATION_FIELD: owner.claim}}]
    owner.armed = owner.recorded = False
    before = repository.get_run("child")
    if mode in {"occupied", "directory"}:
        target = owner.paths["proof"] if mode == "occupied" else root / owner.completion_directory
        if mode == "occupied":
            io_path(target).write_bytes(b"preserve partial proof")
        else:
            io_path(target).mkdir()
        with pytest.raises(ValueError, match="already exist or are redirected"):
            owner.arm()
        assert repository.get_run("child") == before
        assert not io_path(owner.paths["source"]).exists()
        assert io_path(target).exists()
        if mode == "occupied":
            assert io_path(target).read_bytes() == b"preserve partial proof"
        return
    owner.arm()
    owner.record(simulated_stop())
    proof = dict(binding=owner.binding, evidence=dict(authority_sha256=module._digest(owner.frozen),
        settlement_sha256=module._digest(bill), run_success_authorized=False))
    if mode not in {"missing", "late"}:
        _publish(owner.paths["proof"], proof)
    if mode == "tampered":
        io_path(owner.paths["proof"]).write_text(json.dumps({**proof, "binding": {"run_id": "other"}}))
    if mode == "late":
        check = repository._assert_authority

        def inject(connection, expected):
            check(connection, expected)
            _publish(owner.paths["proof"], proof)

        monkeypatch.setattr(repository, "_assert_authority", inject)
    if mode in {"missing", "tampered", "exhausted", "late"}:
        with pytest.raises(ValueError, match="evidence changed" if mode == "late" else "result differs or exhausted budget"):
            owner.settle(None if mode == "late" else proof)
        assert repository.get_run("child") == owner.actual[-1]["run"]
    else:
        report = owner.settle(None if mode == "unconfirmed" else proof)
        assert report["phase"] == ("proof_unconfirmed" if mode == "unconfirmed" else "verified")
        assert report["proof_sha256"] == module._digest(proof)
        assert report["charged_seconds"] == 5. and report["remaining_seconds"] == 298.
        assert report["reserved_epochs"] == 8 and not report["run_success_authorized"]
        assert repository.get_run("child")[VERIFICATION_FIELD] == report
    assert repository.get_run("child")["status"] == "running"
    assert repository.get_run_with_order("run") == owner.frozen[0]
