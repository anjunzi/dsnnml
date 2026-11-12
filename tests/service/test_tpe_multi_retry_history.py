"""Vector preparation provenance with synthetic numerical evidence, real CAS."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service.tpe_retry_reservation import FIELD
from dsnnml.service.tpe_retry_supervision import MultiTPERetryStopRecorder
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_retry_import import import_fixture


def history_fixture(tmp_path, monkeypatch):
    repo, order, request, root, owner, _, _, plan = import_fixture(tmp_path, monkeypatch)
    entry, _ = supervision.seal_multi_retry_import_success(repo, request, order, owner.baseline)
    run = repo.get_run(root.name)
    retry = MultiTPERetryStopRecorder(repo, request, order, run[FIELD])
    retry.arm()  # Synthetic owner for binding tests, not actual process proof.
    with repo._connect() as connection:
        repo._upsert_run(connection, {**run, FIELD: {**retry.prepared, "phase": "executing"}})
    monkeypatch.setattr(supervision, "_historical_import_evidence", lambda *a: "synthetic-vector-journal")
    return repo, order, request, root, entry, plan


def test_vector_history_rechecks_original_seals_without_approving_current_weights(tmp_path, monkeypatch):
    repo, order, request, root, entry, _ = history_fixture(tmp_path, monkeypatch)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        supervision.inspect_retry_preparation_history(repo, request, order)
    report = supervision.inspect_multi_retry_preparation_history(repo, request, order)
    assert {**report["preparation"], "settlement_performed": True} == entry["report"]
    assert report["execution_claimed"] and not report["current_model_verified"]
    assert not report["recovery_authorized"] and not report["settlement_performed"]
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("fault", ["source", "child", "closed", "plan", "cost", "missing", "snapshot", "intent", "verification", "import_stop", "cancel", "journal"])
def test_vector_history_rejects_tampering_and_partial_lifecycle(tmp_path, monkeypatch, fault):
    repo, order, request, root, _, plan = history_fixture(tmp_path, monkeypatch)
    token = CancellationToken()
    if fault in {"source", "child"}:
        key = "run" if fault == "source" else root.name
        repo.upsert_run({**repo.get_run(key), "changed": True})
    elif fault == "plan":
        plan["planned_reserved_epochs"] += 1
    elif fault in {"closed", "cost", "missing"}:
        run = repo.get_run(root.name)
        if fault == "closed":
            run["status"] = "failed"
        elif fault == "cost":
            run[supervision.SUCCESS]["preparation"]["report"]["charged_seconds"] = 0
        else:
            del run[supervision.SUCCESS]
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
    elif fault in {"snapshot", "intent", "verification", "import_stop"}:
        name = {"snapshot": "prepared", "intent": "supervision-start", "verification": "verification-exit", "import_stop": "preparation-exit"}[fault]
        (root / f"tpe-retry-{name}.json").write_text("{}")
    elif fault == "journal":
        calls = []
        def changing(*args):
            calls.append(True)
            return str(len(calls))
        monkeypatch.setattr(supervision, "_historical_import_evidence", changing)
    else:
        token.request("owned historical proof cancellation")
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(CancellationRequested if fault == "cancel" else ValueError):
        supervision.inspect_multi_retry_preparation_history(repo, request, order, cancellation_token=token)
    assert repo.get_run(root.name) == before and _files(root) == files
