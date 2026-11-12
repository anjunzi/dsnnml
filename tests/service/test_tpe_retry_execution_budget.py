"""Execution uses verified import cost, retaining the original import result."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service.tpe_retry_execution import execute_prepared_tpe_retry
from dsnnml.service.tpe_retry_reservation import FIELD
from dsnnml.service.tpe_retry_supervision import TPERetryStopRecorder, load_retry_prepared
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_import_cost import import_fixture


def test_execution_prepared_and_owner_share_supervised_balance_without_rewriting_import(tmp_path, monkeypatch):
    repo, order, request, root, import_owner, _, _, _ = import_fixture(tmp_path, monkeypatch)
    entry, _ = supervision.seal_retry_import_success(repo, request, order, import_owner.baseline)
    original, files = repo.get_run(root.name), _files(root)
    ready = supervision.load_retry_execution_prepared(repo, request, order)
    assert ready == {**original[FIELD], "charged_seconds": entry["report"]["charged_seconds"],
                     "remaining_seconds": entry["report"]["remaining_seconds"]}
    assert ready != original[FIELD]
    assert repo.get_run(root.name) == original and _files(root) == files
    owner = TPERetryStopRecorder(repo, request, order, original[FIELD])
    assert owner.prepared == ready
    owner.arm()
    assert load_retry_prepared(repo, request, order) == ready
    assert repo.get_run(root.name) == original


@pytest.mark.parametrize("fault", ["missing", "exhausted", "cost", "result", "receipt", "numeric", "cancel"])
def test_execution_rejects_unverified_balance_before_claim_or_training(tmp_path, monkeypatch, fault):
    repo, order, request, root, owner, _, numerical, _ = import_fixture(tmp_path, monkeypatch,
                                                                      150. if fault == "exhausted" else 7.)
    if fault != "missing":
        supervision.seal_retry_import_success(repo, request, order, owner.baseline)
    if fault in {"cost", "result"}:
        run = repo.get_run(root.name)
        section = "report" if fault == "cost" else "result"
        run[supervision.SUCCESS]["preparation"][section]["charged_seconds"] = -1.
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
    elif fault == "receipt":
        (root / "tpe-retry-preparation-exit.json").write_text("{}")
    elif fault == "numeric":
        numerical[0][0]["changed"] = True
    token = CancellationToken()
    if fault == "cancel":
        token.request("cancel execution admission")
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(CancellationRequested if fault == "cancel" else ValueError):
        execute_prepared_tpe_retry(repo, tmp_path, "run", root.name, cancellation_token=token)
    assert repo.get_run(root.name) == before and _files(root) == files
    if fault in {"missing", "exhausted", "cost", "result"}:
        with pytest.raises(ValueError):
            TPERetryStopRecorder(repo, request, order, before[FIELD])
        assert repo.get_run(root.name) == before and _files(root) == files


def test_execution_rejects_authority_change_after_numerical_proof(tmp_path, monkeypatch):
    repo, order, request, root, owner, _, _, _ = import_fixture(tmp_path, monkeypatch)
    supervision.seal_retry_import_success(repo, request, order, owner.baseline)
    load = supervision.load_retry_execution_prepared

    def changed(*args, **kwargs):
        ready = load(*args, **kwargs)
        repo.upsert_run({**repo.get_run("run"), "changed": True})
        return ready

    monkeypatch.setattr(supervision, "load_retry_execution_prepared", changed)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        execute_prepared_tpe_retry(repo, tmp_path, "run", root.name)
    assert repo.get_run(root.name) == before and _files(root) == files
