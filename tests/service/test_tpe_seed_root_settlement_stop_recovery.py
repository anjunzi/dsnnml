"""Actual live settlement stop recovery, no restart or inferred exit proof."""

import os

import pytest

from dsnnml.service import tpe_seed_root_finalization_supervision as finalization
from dsnnml.service import tpe_seed_root_settlement_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_seed_root_completion import complete_seeded_root_run
from dsnnml.service.tpe_seed_root_completion_verification import (
    execute_owned_root_completion_verification,
)
from dsnnml.service.tpe_seed_root_finalization_settlement import ROOT_FINALIZATION_SETTLEMENT_FIELD
from dsnnml.service.tpe_seed_root_settlement_reconciliation import load_reconciled_root_settlement
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_root_completion import published_root
from tests.service.test_tpe_seed_root_completion_verification import _crash
from tests.service.test_tpe_seed_root_settlement_supervision import _claimed, _committed


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows live settlement stop recovery")
@pytest.mark.parametrize("mode", ["alternate_claim", "alternate_commit", "ack_commit", "partial_claim"])
def test_live_settlement_receipt_recovery_retains_authority(tmp_path, monkeypatch, mode):
    repository = published_root(tmp_path, monkeypatch, timeout_seconds=300)
    execute_owned_root_completion_verification(repository, tmp_path, "run")
    _forbid_writes(monkeypatch)
    monkeypatch.setattr(finalization, "_root_finalization_worker", _crash)
    monkeypatch.setattr(supervision, "_root_settlement_worker", _claimed if mode.endswith("claim") else _committed)
    root = tmp_path / "run"
    files = _files(root)
    primary, alternate = supervision._paths(root)[2], supervision._recovered_path(root)
    publish, calls = supervision._publish, []

    def injected(path, value):
        if path in (primary, alternate):
            calls.append(path.name)
        if path == primary:
            if mode == "ack_commit":
                publish(path, value)
            elif mode == "partial_claim":
                path.write_bytes(b"incomplete settlement exit")
            raise OSError("injected settlement stop write error")
        return publish(path, value)
    monkeypatch.setattr(supervision, "_publish", injected)
    with pytest.raises(NodeExecutionError, match="exitcode=85") as caught:
        complete_seeded_root_run(repository, tmp_path, "run")
    current, after = repository.get_run("run"), _files(root)
    assert all(after[key] == value for key, value in files.items())
    if mode == "partial_claim":
        assert current["status"] == "running"
        assert current[ROOT_FINALIZATION_SETTLEMENT_FIELD]["phase"] == "settling"
        assert calls == [primary.name] and not alternate.exists()
        assert primary.read_bytes() == b"incomplete settlement exit"
        assert not hasattr(caught.value, "seeded_root_finalization_settlement")
    else:
        expected = primary if mode == "ack_commit" else alternate
        assert calls == ([primary.name] if mode == "ack_commit" else [primary.name, alternate.name])
        assert primary.exists() == (mode == "ack_commit")
        assert current["status"] == "failed"
        report = caught.value.seeded_root_finalization_settlement
        assert current[ROOT_FINALIZATION_SETTLEMENT_FIELD] == report
        if mode.endswith("claim"):
            assert report["phase"] == "reconciled"
            assert report["observation"]["stopped"]["receipt_path"] == expected.name
            assert load_reconciled_root_settlement(repository, tmp_path, "run")["reconciliation"] == report
        else:
            assert report["phase"] == "settled"
            assert supervision.load_owned_root_finalization_settlement(repository, tmp_path, "run")["stopped"]["receipt_path"] == expected.name
    with pytest.raises(ValueError, match="consumed"):
        complete_seeded_root_run(repository, tmp_path, "run")
    assert repository.get_run("run") == current and _files(root) == after
    if mode.startswith("alternate"):
        primary.write_bytes(alternate.read_bytes())
        changed = _files(root)
        with pytest.raises(ValueError, match="exactly one stop receipt"):
            if mode.endswith("claim"):
                load_reconciled_root_settlement(repository, tmp_path, "run")
            else:
                supervision.load_owned_root_finalization_settlement(repository, tmp_path, "run")
        assert repository.get_run("run") == current and _files(root) == changed
