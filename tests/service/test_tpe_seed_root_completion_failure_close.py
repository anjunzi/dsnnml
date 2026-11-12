"""Unified completion closes only its stopped uncommitted finalization failure."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_seed_root_finalization_settlement as settlement
from dsnnml.service import tpe_seed_root_finalization_supervision as supervision
from dsnnml.service import tpe_seed_root_settlement_supervision as settlement_supervision
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_seed_root_completion import complete_seeded_root_run
from dsnnml.service.tpe_seed_root_completion_verification import (
    execute_owned_root_completion_verification,
)
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_completion_verification import _CancelAtProof
from tests.service.test_tpe_seed_root_completion import published_root
from tests.service.test_tpe_seed_root_completion_verification import _crash
from tests.service.test_tpe_seed_root_finalization_supervision import (
    _paused_after_claim,
    _postcommit,
    _precommit,
)
from tests.service.test_tpe_seed_root_settlement_supervision import _claimed, _committed


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows unified stopped failure close")
@pytest.mark.parametrize("mode", ["preclaim", "partial", "cancel", "committed", "missing_stop", "settlement_error",
                                 "settlement_claimed", "settlement_committed", "settlement_missing_stop", "settlement_preclaim"])
def test_unified_failure_close_preserves_original_error_and_no_restart(tmp_path, monkeypatch, mode):
    repository = published_root(tmp_path, monkeypatch, timeout_seconds=300)
    execute_owned_root_completion_verification(repository, tmp_path, "run")
    root = tmp_path / "run"
    _forbid_writes(monkeypatch)
    worker = {"preclaim": _crash, "partial": _precommit, "cancel": _paused_after_claim,
              "committed": _postcommit, "missing_stop": _crash, "settlement_error": _crash,
              "settlement_claimed": _crash, "settlement_committed": _crash, "settlement_missing_stop": _crash,
              "settlement_preclaim": _crash}[mode]
    monkeypatch.setattr(supervision, "_root_finalization_worker", worker)
    if mode == "missing_stop":
        publish = supervision._publish

        def fail_stop(path, value):
            if path.name in {"seeded-tpe-root-finalization-exit.json", "seeded-tpe-root-finalization-exit-recovered.json"}:
                raise OSError("injected unified stop write failure")
            return publish(path, value)
        monkeypatch.setattr(supervision, "_publish", fail_stop)
    if mode in {"settlement_claimed", "settlement_committed", "settlement_missing_stop"}:
        monkeypatch.setattr(settlement_supervision, "_root_settlement_worker",
                            _claimed if mode == "settlement_claimed" else _committed)
    if mode == "settlement_preclaim":
        monkeypatch.setattr(settlement_supervision, "_root_settlement_worker", _crash)
    if mode == "settlement_missing_stop":
        publish = settlement_supervision._publish

        def fail_settlement_stop(path, value):
            if path.name in {"seeded-tpe-root-settlement-exit.json", "seeded-tpe-root-settlement-exit-recovered.json"}:
                raise OSError("injected settlement stop persistence failure")
            return publish(path, value)
        monkeypatch.setattr(settlement_supervision, "_publish", fail_settlement_stop)
    calls, close = [], settlement_supervision.execute_owned_root_finalization_settlement

    def counted(*args, **kwargs):
        calls.append(True)
        if mode == "settlement_error":
            raise OSError("injected unified settlement admission failure")
        return close(*args, **kwargs)
    monkeypatch.setattr(settlement_supervision, "execute_owned_root_finalization_settlement", counted)
    files = _files(root)
    token = _CancelAtProof(root / "test-completion-proof-paused") if mode == "cancel" else None
    with pytest.raises(CancellationRequested if mode == "cancel" else NodeExecutionError) as failure:
        complete_seeded_root_run(repository, tmp_path, "run", cancellation_token=token)
    if mode != "cancel":
        assert "exitcode=85" in str(failure.value)
    current = repository.get_run("run")
    field = settlement.ROOT_FINALIZATION_SETTLEMENT_FIELD
    if mode in {"preclaim", "partial", "cancel", "settlement_claimed", "settlement_committed", "settlement_preclaim"}:
        assert calls == [True]
        report = failure.value.seeded_root_finalization_settlement
        assert current[field] == report and report["phase"] == ("reconciled" if mode in {
            "settlement_claimed", "settlement_preclaim"} else "settled")
        assert current["status"] == ("canceled" if mode == "cancel" else "failed")
        if mode.startswith("settlement_"):
            assert "exitcode=85" in failure.value.seeded_root_settlement_execution_error
        if mode == "settlement_preclaim":
            from dsnnml.service.tpe_seed_root_settlement_reconciliation import (
                load_reconciled_root_settlement,
            )

            assert report["observation"]["phase"] == "preclaim_stopped"
            assert field not in report["before_run"]
            assert load_reconciled_root_settlement(repository, tmp_path, "run")["run"] == current
    elif mode == "settlement_missing_stop":
        assert calls == [True] and current["status"] == "failed" and current[field]["phase"] == "settled"
        assert not hasattr(failure.value, "seeded_root_finalization_settlement")
        assert hasattr(failure.value, "seeded_root_finalization_settlement_error")
    else:
        assert field not in current and not hasattr(failure.value, "seeded_root_finalization_settlement")
        assert calls == ([True] if mode == "settlement_error" else [])
        assert current["status"] == ("succeeded" if mode == "committed" else "running")
        if mode == "settlement_error":
            assert "injected unified settlement admission failure" in failure.value.seeded_root_finalization_settlement_error
        if mode == "missing_stop":
            assert "injected unified stop write failure" in str(failure.value.__cause__.exit_evidence_error)
            assert not hasattr(failure.value, "seeded_root_finalization_stopped")
    after = _files(root)
    assert all(after[key] == value for key, value in files.items())
    if mode == "committed":
        assert complete_seeded_root_run(repository, tmp_path, "run") == (current, True)
    else:
        with pytest.raises((ValueError, NodeExecutionError)):
            complete_seeded_root_run(repository, tmp_path, "run")
    assert repository.get_run("run") == current and _files(root) == after
    assert calls == ([] if mode in {"committed", "missing_stop"} else [True])
