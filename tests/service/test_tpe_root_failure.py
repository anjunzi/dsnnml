"""Real root authority and failure closure; attempt/stop evidence simulated."""

import copy

import pytest

from dsnnml.service import tpe_failure as failure
from dsnnml.service.tpe_failure_completion import close_root_training_failure
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_root_dispatch import _setup


@pytest.mark.parametrize("fault", [None, "completed", "canceled", "short_stop", "attempt_race", "authority_race", "later_stage", "replica"])
def test_root_failure_requires_stable_failed_attempt_and_bounding_stop(tmp_path, monkeypatch, fault):
    repo, root = _setup(tmp_path)
    report = {"phase": "failed", "charged_seconds": 12., "reserved_epochs": 2}
    stopped = {"elapsed_seconds_upper_bound": 15.}
    if fault in {"completed", "canceled"}:
        report["phase"] = "trials_completed" if fault == "completed" else "canceled"
    elif fault == "short_stop":
        stopped["elapsed_seconds_upper_bound"] = 1.
    elif fault == "later_stage":
        with repo._connect() as connection:
            repo._upsert_run(connection, {**repo.get_run(root.name), "tpe_delivery_reservation": {}})
    elif fault == "replica":
        (root / "status.json").write_text("{}")
    calls = []

    def attempt(*args, **kwargs):
        calls.append(True)
        if fault == "attempt_race":
            report["changed"] = len(calls)
        elif fault == "authority_race":
            repo.upsert_run({**repo.get_run(root.name), "changed": True})
        return copy.deepcopy(report)

    monkeypatch.setattr(failure, "inspect_tpe_attempt", attempt)
    monkeypatch.setattr(failure, "inspect_tpe_stopped", lambda *a: copy.deepcopy(stopped))
    before, files = repo.get_run(root.name), _files(root)
    if fault:
        with pytest.raises(ValueError):
            failure.inspect_root_training_failure(repo, tmp_path, root.name)
        assert _files(root) == files
    else:
        proof = failure.inspect_root_training_failure(repo, tmp_path, root.name)
        assert proof["charged_seconds"] == 15. and proof["remaining_seconds"] == 105.
        assert not proof["closure_authorized"] and not proof["recovery_authorized"]
        assert repo.get_run(root.name) == before and _files(root) == files
        final, reused = close_root_training_failure(repo, tmp_path, root.name, error="owned failed attempt")
        assert not reused and final["status"] == "failed"
        snapshot = _files(root)
        assert failure.inspect_closed_root_training_failure(repo, tmp_path, root.name)["bill_sha256"] == proof["bill_sha256"]
        assert close_root_training_failure(repo, tmp_path, root.name, error="owned failed attempt") == (final, True)
        assert _files(root) == snapshot
