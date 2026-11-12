"""Vector execution gates require live numerical and supervised import proof."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_retry_preparation_supervision as preparation
from dsnnml.service.tpe_retry_execution import (
    execute_prepared_multi_tpe_retry,
    execute_prepared_tpe_retry,
)
from dsnnml.service.tpe_retry_reservation import FIELD
from dsnnml.service.tpe_retry_supervision import (
    MultiTPERetryStopRecorder,
    TPERetryStopRecorder,
    load_multi_retry_prepared,
)
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_retry_import import import_fixture


def test_vector_budget_and_owner_preserve_original_import(tmp_path, monkeypatch):
    repo, order, request, root, owner, _, _, _ = import_fixture(tmp_path, monkeypatch)
    entry, _ = preparation.seal_multi_retry_import_success(repo, request, order, owner.baseline)
    before, files = repo.get_run(root.name), _files(root)
    ready = preparation.load_multi_retry_execution_prepared(repo, request, order)
    assert ready == {**before[FIELD], "charged_seconds": entry["report"]["charged_seconds"],
                     "remaining_seconds": entry["report"]["remaining_seconds"]}
    assert ready != before[FIELD] and repo.get_run(root.name) == before and _files(root) == files
    with pytest.raises(ValueError):
        execute_prepared_tpe_retry(repo, tmp_path, "run", root.name)
    with pytest.raises(ValueError):
        TPERetryStopRecorder(repo, request, order, before[FIELD])
    vector_owner = MultiTPERetryStopRecorder(repo, request, order, before[FIELD])
    assert vector_owner.prepared == ready
    vector_owner.arm()
    assert load_multi_retry_prepared(repo, request, order) == ready
    with pytest.raises(ValueError):
        vector_owner.arm()
    assert repo.get_run(root.name) == before


@pytest.mark.parametrize("fault", ["missing", "exhausted", "cost", "result", "receipt", "numeric", "cancel"])
def test_vector_execution_rejects_before_claim_or_training(tmp_path, monkeypatch, fault):
    repo, order, request, root, owner, _, numerical, _ = import_fixture(tmp_path, monkeypatch, 150. if fault == "exhausted" else 7.)
    if fault != "missing":
        preparation.seal_multi_retry_import_success(repo, request, order, owner.baseline)
    if fault in {"cost", "result"}:
        run = repo.get_run(root.name)
        run[preparation.SUCCESS]["preparation"]["report" if fault == "cost" else "result"]["charged_seconds"] = -1
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
    elif fault == "receipt":
        (root / "tpe-retry-preparation-exit.json").write_text("{}")
    elif fault == "numeric":
        numerical[0][0]["changed"] = True
    token = CancellationToken()
    if fault == "cancel":
        token.request("owned execution preclaim cancellation")
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(CancellationRequested if fault == "cancel" else ValueError):
        execute_prepared_multi_tpe_retry(repo, tmp_path, "run", root.name, cancellation_token=token)
    assert repo.get_run(root.name) == before and _files(root) == files
    if fault in {"missing", "exhausted", "cost", "result"}:
        with pytest.raises(ValueError):
            MultiTPERetryStopRecorder(repo, request, order, before[FIELD])


def test_vector_execution_rechecks_full_authority_after_import_proof(tmp_path, monkeypatch):
    repo, order, request, root, owner, _, _, _ = import_fixture(tmp_path, monkeypatch)
    preparation.seal_multi_retry_import_success(repo, request, order, owner.baseline)
    loader = preparation.load_multi_retry_execution_prepared

    def changed(*args, **kwargs):
        ready = loader(*args, **kwargs)
        repo.upsert_run({**repo.get_run("run"), "changed": True})
        return ready

    monkeypatch.setattr(preparation, "load_multi_retry_execution_prepared", changed)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        execute_prepared_multi_tpe_retry(repo, tmp_path, "run", root.name)
    assert repo.get_run(root.name) == before and _files(root) == files
