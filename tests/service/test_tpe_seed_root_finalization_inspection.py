"""Actual stopped lifecycle classification revalidates source, not just receipts."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_seed_root_finalization_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_seed_root_completion_verification import (
    execute_owned_root_completion_verification,
)
from dsnnml.service.tpe_seed_root_finalization_inspection import inspect_root_finalization
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_completion_verification import _CancelAtProof
from tests.service.test_tpe_seed_root_completion import published_root
from tests.service.test_tpe_seed_root_completion_verification import _crash
from tests.service.test_tpe_seed_root_finalization_supervision import (
    _controlled,
    _paused_after_claim,
    _postcommit,
    _precommit,
)


def _failed(context):
    from dsnnml.service import tpe_seed_root_finalization as finalization

    def fail(*args, **kwargs):
        raise ValueError("injected handled finalization failure")
    finalization.inspect_root_completion_verification = fail
    return _controlled(context, None)


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows finalization inspection")
@pytest.mark.parametrize("phase", ["preclaim_stopped", "finalization_interrupted", "failed", "canceled", "completed"])
def test_finalization_inspection_is_full_read_only_and_not_authority(tmp_path, monkeypatch, phase):
    repository = published_root(tmp_path, monkeypatch, timeout_seconds=300)
    execute_owned_root_completion_verification(repository, tmp_path, "run")
    root = tmp_path / "run"
    _forbid_writes(monkeypatch)
    monkeypatch.setattr(supervision, "_root_finalization_worker", {
        "preclaim_stopped": _crash, "finalization_interrupted": _precommit,
        "failed": _failed, "canceled": _paused_after_claim, "completed": _postcommit,
    }[phase])
    token = _CancelAtProof(root / "test-completion-proof-paused") if phase == "canceled" else None
    with pytest.raises(CancellationRequested if phase == "canceled" else NodeExecutionError):
        supervision.execute_owned_root_finalization(repository, tmp_path, "run", cancellation_token=token)
    current, files = repository.get_run_with_order("run"), _files(root)
    observed = inspect_root_finalization(repository, tmp_path, "run")
    assert observed["phase"] == phase
    assert observed["completion_committed"] == (phase == "completed")
    assert not observed["settlement_performed"] and not observed["recovery_authorized"]
    assert not observed["run_success_authorized"]
    assert observed["charged_seconds"] == observed["stopped"]["charged_seconds"]
    assert observed["remaining_seconds"] == observed["stopped"]["remaining_seconds"]
    assert observed["files_may_exist"] == (phase in {"finalization_interrupted", "completed"})
    assert set(observed["files"]) == ({"card.json", "entry.json", "run.json"} if phase == "completed"
                                     else {"card.json", "entry.json"} if phase == "finalization_interrupted" else set())
    assert repository.get_run_with_order("run") == current and _files(root) == files
    token = CancellationToken()
    token.request("cancel readonly inspection")
    with pytest.raises(CancellationRequested):
        inspect_root_finalization(repository, tmp_path, "run", cancellation_token=token)
    assert repository.get_run_with_order("run") == current and _files(root) == files
    if phase == "completed":
        assert inspect_root_finalization(repository, tmp_path, "run") == observed
    if phase == "finalization_interrupted":
        # Partial final files do not bypass proof of the published numerical source.
        model = root / "onnx/blackbox_step.onnx"
        model.write_bytes(model.read_bytes() + b"tampered")
        changed = _files(root)
        with pytest.raises(ValueError):
            inspect_root_finalization(repository, tmp_path, "run")
        assert repository.get_run_with_order("run") == current and _files(root) == changed
    if phase == "failed":
        # A copied source plus stop receipt cannot hide unrelated authority edits.
        changed = {**current["run"], "maintenance_note": "concurrent edit"}
        with repository._connect() as connection:
            repository._upsert_run(connection, changed)
        with pytest.raises(ValueError, match="current authority"):
            inspect_root_finalization(repository, tmp_path, "run")
        assert repository.get_run("run") == changed and _files(root) == files
