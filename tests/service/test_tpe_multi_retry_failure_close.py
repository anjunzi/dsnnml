"""Vector closure transactions and replica repair; mocked numerical bills."""

import copy
import json

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_failure as failure
from dsnnml.service.tpe_failure_completion import close_multi_training_retry_failure
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_retry_registration import _source, _status
from tests.service.test_tpe_retry_registration import child


def fixture(tmp_path, monkeypatch, phase):
    repo, _, source = _source(tmp_path)
    run = child(source, "close-vector")
    repo.reserve_retry(source=source, initial_run=run)
    root = tmp_path / run["job_id"]
    _status(repo, root, run, "running")
    report = {"phase": phase, "charged_seconds": 30., "remaining_seconds": 90., "reserved_epochs": 3,
              "settlement_performed": False, "recovery_authorized": False}
    with repo._connect() as connection:
        repo._upsert_run(connection, {**repo.get_run(root.name), "tpe_supervised_settlement": {**report, "settlement_performed": True}})
    monkeypatch.setattr(failure, "load_multi_retry_prepared", lambda *a: {})
    for name in ("inspect_multi_retry_settlement", "inspect_multi_interrupted_retry", "inspect_multi_uncommitted_retry", "inspect_multi_preclaim_retry"):
        monkeypatch.setattr(failure, name, lambda *a, **k: copy.deepcopy(report))
    return repo, root


@pytest.mark.parametrize("canceled", [False, True])
@pytest.mark.parametrize("point", [None, "tpe_failure_before_commit", "tpe_failure_before_status_replace"])
def test_vector_close_preserves_bill_and_repairs_only_owned_status(tmp_path, monkeypatch, canceled, point):
    repo, root = fixture(tmp_path, monkeypatch, "canceled" if canceled else "failed")
    source, bill = repo.get_run("run"), repo.get_run(root.name)["tpe_supervised_settlement"]
    class Stop:
        def raise_if_requested(self, phase):
            if phase == point:
                raise CancellationRequested("owned close stop", phase)
    if point:
        with pytest.raises(CancellationRequested):
            close_multi_training_retry_failure(repo, tmp_path, root.name, error="owned stop", canceled=canceled, cancellation_token=Stop())
        expected = "running" if point.endswith("before_commit") else "canceled" if canceled else "failed"
        assert repo.get_run(root.name)["status"] == expected
        assert json.loads((root / "status.json").read_text())["status"] == "running"
    final, reused = close_multi_training_retry_failure(repo, tmp_path, root.name, error="owned stop", canceled=canceled)
    assert reused == bool(point) and final["status"] == ("canceled" if canceled else "failed")
    assert final["tpe_supervised_settlement"] == bill and repo.get_run("run") == source
    assert json.loads((root / "status.json").read_text()) == final
    files = _files(root)
    assert close_multi_training_retry_failure(repo, tmp_path, root.name, error="owned stop", canceled=canceled) == (final, True)
    assert _files(root) == files


@pytest.mark.parametrize("phase,canceled", [("canceled", False), ("failed", True), ("trials_completed", False)])
def test_vector_closure_cannot_relabel_outcomes(tmp_path, monkeypatch, phase, canceled):
    repo, root = fixture(tmp_path, monkeypatch, phase)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        close_multi_training_retry_failure(repo, tmp_path, root.name, error="wrong outcome", canceled=canceled)
    assert repo.get_run(root.name) == before and _files(root) == files
