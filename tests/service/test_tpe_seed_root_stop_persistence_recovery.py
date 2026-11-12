"""Recover only the still-live owner's observed stop, never infer missing evidence."""

import os

import pytest

from dsnnml.service import tpe_seed_root_finalization_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_seed_root_completion import complete_seeded_root_run
from dsnnml.service.tpe_seed_root_completion_verification import (
    execute_owned_root_completion_verification,
)
from dsnnml.service.tpe_seed_root_finalization_settlement import load_settled_root_finalization
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_root_completion import published_root
from tests.service.test_tpe_seed_root_completion_verification import _crash
from tests.service.test_tpe_seed_root_finalization_supervision import _postcommit


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows observed stop persistence recovery")
@pytest.mark.parametrize("mode", ["alternate", "ack", "partial", "committed"])
def test_live_stop_persistence_recovery_never_overwrites_or_reexecutes(tmp_path, monkeypatch, mode):
    repository = published_root(tmp_path, monkeypatch, timeout_seconds=300)
    execute_owned_root_completion_verification(repository, tmp_path, "run")
    root = tmp_path / "run"
    files = _files(root)
    _forbid_writes(monkeypatch)
    monkeypatch.setattr(supervision, "_root_finalization_worker", _postcommit if mode == "committed" else _crash)
    publish, calls = supervision._publish, []
    primary = root / "seeded-tpe-root-finalization-exit.json"
    alternate = root / "seeded-tpe-root-finalization-exit-recovered.json"

    def injected(path, value):
        if path in (primary, alternate):
            calls.append(path.name)
        if path == primary:
            if mode == "ack":
                publish(path, value)
            elif mode == "partial":
                path.write_bytes(b"partial stop evidence")
            raise OSError("injected primary stop persistence failure")
        return publish(path, value)
    monkeypatch.setattr(supervision, "_publish", injected)
    with pytest.raises(NodeExecutionError, match="exitcode=85") as failure:
        complete_seeded_root_run(repository, tmp_path, "run")
    current, after = repository.get_run("run"), _files(root)
    assert all(after[key] == value for key, value in files.items())
    if mode == "partial":
        assert calls == [primary.name] and primary.read_bytes() == b"partial stop evidence"
        assert not alternate.exists() and current["status"] == "running"
        assert not hasattr(failure.value, "seeded_root_finalization_stopped")
        assert not hasattr(failure.value, "seeded_root_finalization_settlement")
    else:
        expected = primary if mode == "ack" else alternate
        assert calls == ([primary.name] if mode == "ack" else [primary.name, alternate.name])
        assert primary.exists() == (mode == "ack") and alternate.exists() == (mode != "ack")
        assert failure.value.seeded_root_finalization_stopped["receipt_path"] == expected.name
        assert current["status"] == ("succeeded" if mode == "committed" else "failed")
        if mode != "committed":
            report = failure.value.seeded_root_finalization_settlement
            assert report["observation"]["stopped"]["receipt_path"] == expected.name
            assert load_settled_root_finalization(repository, tmp_path, "run")["settlement"] == report
    if mode == "committed":
        assert complete_seeded_root_run(repository, tmp_path, "run") == (current, True)
    else:
        with pytest.raises((ValueError, NodeExecutionError)):
            complete_seeded_root_run(repository, tmp_path, "run")
    assert repository.get_run("run") == current and _files(root) == after
    if mode in {"alternate", "committed"}:
        # Even identical bytes in two receipts are ambiguous, never silently chosen.
        primary.write_bytes(alternate.read_bytes())
        changed = _files(root)
        with pytest.raises(ValueError, match="exactly one stop receipt"):
            if mode == "committed":
                complete_seeded_root_run(repository, tmp_path, "run")
            else:
                load_settled_root_finalization(repository, tmp_path, "run")
        assert repository.get_run("run") == current and _files(root) == changed
