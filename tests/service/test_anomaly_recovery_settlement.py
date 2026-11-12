"""Settlement transaction checks; supervisor observations are explicitly injected."""

from types import SimpleNamespace

import pytest

from dsnnml.service import anomaly_search_authority as authority
from dsnnml.service import anomaly_search_supervision as supervision
from dsnnml.service.anomaly_preview_budget import EXECUTION_FIELD, FIELD, settle_recovery_exit
from tests.service.test_anomaly_preview_budget import setup
from tests.service.test_anomaly_retry_reservation import child, evidence
from tests.service.test_anomaly_search_execution import context


@pytest.mark.parametrize("outcome", ["succeeded", "failed"])
def test_settlement_atomic_rollback_and_no_double_charge(tmp_path, monkeypatch, outcome):
    repo = setup(tmp_path)
    proof = evidence(repo)
    run, _ = repo.reserve_retry(source=repo.get_run_with_order("root"), initial_run=child(), anomaly_recovery=proof)
    repo.upsert_run({**run, "status": "running"})
    source = context(tmp_path)
    # These mocks isolate the real SQLite transaction; they do not prove exit.
    active = SimpleNamespace(request_id="test", envelope=source.envelope, runtime=source.runtime)
    def observed(*args, **kwargs):
        return dict(contexts={run["job_id"]: active},
                    records=[repo.get_run_with_order(run["job_id"]), repo.get_run_with_order("root")], recheck=lambda: None)
    monkeypatch.setattr(authority, "reconstruct_anomaly_search_contexts", observed)
    monkeypatch.setattr(supervision, "inspect_anomaly_exit", lambda *a, **k: dict(
        inherited_elapsed_seconds=proof["budget"]["charged_seconds"], elapsed_seconds_upper_bound=3., receipt_sha256="a" * 64))
    before = repo.get_run("root")
    write = repo._upsert_run
    def fail_child(connection, value):
        if value["job_id"] == run["job_id"]:
            raise RuntimeError("settlement insert failed")
        return write(connection, value)
    monkeypatch.setattr(repo, "_upsert_run", fail_child)
    with pytest.raises(RuntimeError, match="insert failed"):
        settle_recovery_exit(repo, tmp_path, run["job_id"], outcome=outcome)
    assert repo.get_run("root") == before
    assert "anomaly_search_recovery_settlement" not in repo.get_run(run["job_id"])
    monkeypatch.setattr(repo, "_upsert_run", write)
    settled = settle_recovery_exit(repo, tmp_path, run["job_id"], outcome=outcome)
    assert settled["charged_seconds"] == before[FIELD]["charged_seconds"] + 3
    assert repo.get_run("root")[EXECUTION_FIELD] is None
    repo.upsert_run({**repo.get_run(run["job_id"]), "status": outcome})
    def forbidden(*args, **kwargs):
        raise AssertionError("committed settlement replay cannot inspect workers or re-execute")
    monkeypatch.setattr(authority, "reconstruct_anomaly_search_contexts", forbidden)
    monkeypatch.setattr(supervision, "inspect_anomaly_exit", forbidden)
    assert settle_recovery_exit(repo, tmp_path, run["job_id"], outcome=outcome) == settled
    with pytest.raises(ValueError, match="committed settlement"):
        settle_recovery_exit(repo, tmp_path, run["job_id"], outcome="failed" if outcome == "succeeded" else "succeeded")
    assert repo.get_run("root")[FIELD]["charged_seconds"] == settled["charged_seconds"]
