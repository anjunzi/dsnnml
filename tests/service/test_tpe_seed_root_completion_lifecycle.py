"""Unified root completion owns verification once, never resumes failed proof."""

import os

import pytest

from dsnnml.service import tpe_seed_root_completion_verification as verification
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_seed_root_completion import complete_seeded_root_run
from dsnnml.service.tpe_seed_root_finalization import ROOT_COMPLETION_FIELD, ROOT_FINALIZATION_FIELD
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_root_completion import published_root
from tests.service.test_tpe_seed_root_completion_verification import _crash, _no_training


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows unified owned root completion")
@pytest.mark.parametrize("mode", ["fresh", "verified", "stopped"])
def test_unified_root_completion_never_restarts_consumed_proof(tmp_path, monkeypatch, mode):
    repository = published_root(tmp_path, monkeypatch, timeout_seconds=300)
    root = tmp_path / "run"
    _forbid_writes(monkeypatch)
    monkeypatch.setattr(verification, "_root_completion_proof_worker", _crash if mode == "stopped" else _no_training)
    dispatch = verification.execute_owned_root_completion_verification
    calls = []

    def count(*args, **kwargs):
        calls.append(True)
        return dispatch(*args, **kwargs)
    monkeypatch.setattr(verification, "execute_owned_root_completion_verification", count)
    if mode == "verified":
        dispatch(repository, tmp_path, "run")
    original = repository.get_run("run")
    files = _files(root)
    if mode == "stopped":
        with pytest.raises(NodeExecutionError):
            complete_seeded_root_run(repository, tmp_path, "run")
        current = repository.get_run("run")
        assert current[verification.ROOT_VERIFICATION_FIELD]["phase"] == "verification_stopped"
        assert current["status"] == "running" and ROOT_COMPLETION_FIELD not in current
        assert ROOT_FINALIZATION_FIELD not in current and len(calls) == 1
        after = _files(root)
        with pytest.raises(ValueError, match="committed verified"):
            complete_seeded_root_run(repository, tmp_path, "run")
        assert repository.get_run("run") == current and _files(root) == after and len(calls) == 1
    else:
        final, already = complete_seeded_root_run(repository, tmp_path, "run")
        assert not already and final["status"] == "succeeded" and final["acceptance_status"] == "failed"
        assert final[verification.ROOT_VERIFICATION_FIELD]["phase"] == "verified"
        assert final[ROOT_FINALIZATION_FIELD]["phase"] == "completed"
        assert len(calls) == (1 if mode == "fresh" else 0)
        if mode == "verified":
            assert final[verification.ROOT_VERIFICATION_FIELD] == original[verification.ROOT_VERIFICATION_FIELD]
        after = _files(root)
        assert complete_seeded_root_run(repository, tmp_path, "run") == (final, True)
        assert repository.get_run("run") == final and _files(root) == after
        assert len(calls) == (1 if mode == "fresh" else 0)
    after = _files(root)
    assert all(after[key] == value for key, value in files.items())
