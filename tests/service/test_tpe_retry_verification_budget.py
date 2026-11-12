"""Protected supervised balance consumption; simulated plans, real transactions."""

import pytest

from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service.tpe_retry_preparation import prepare_tpe_retry_dispatch
from dsnnml.service.tpe_retry_reservation import FIELD
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_verification_cost import cost_fixture


@pytest.mark.parametrize("phase", ["reserved", "preparing"])
def test_verified_budget_uses_actual_repository_without_changing_original_result(tmp_path, monkeypatch, phase):
    repo, order, request, root, owner, _ = cost_fixture(tmp_path, monkeypatch)
    entry, _ = supervision.seal_retry_verification_success(repo, request, order, owner.baseline)
    if phase == "preparing":
        run = repo.get_run(root.name)
        run[FIELD]["phase"] = phase
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
    before, snapshot = repo.get_run(root.name), _files(root)
    assert supervision.load_retry_verification_budget(repo, request, order, entry["result"]) == entry["report"]
    assert repo.get_run(root.name) == before and _files(root) == snapshot


@pytest.mark.parametrize("fault", ["missing", "exhausted", "malformed", "receipt"])
def test_import_never_falls_back_to_observed_balance(tmp_path, monkeypatch, fault):
    repo, order, request, root, owner, _ = cost_fixture(tmp_path, monkeypatch, 150. if fault == "exhausted" else 5.)
    if fault != "missing":
        supervision.seal_retry_verification_success(repo, request, order, owner.baseline)
    if fault == "malformed":
        run = repo.get_run(root.name)
        run[supervision.SUCCESS]["verification"]["report"]["result_sha256"] = "changed"
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
    elif fault == "receipt":
        (root / "tpe-retry-verification-exit.json").write_text("{}")
    before, snapshot = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        prepare_tpe_retry_dispatch(repo, tmp_path, "run", root.name)
    after = repo.get_run(root.name)
    if fault == "receipt":
        assert after[FIELD]["phase"] == "preparation_failed"
        assert after[FIELD]["charged_seconds"] >= before[supervision.SUCCESS]["verification"]["report"]["charged_seconds"]
    else:
        assert after == before
    assert _files(root) == snapshot and not (root / "tpe").exists()


@pytest.mark.parametrize("fault", ["source", "child", "plan", "result"])
def test_importing_frozen_verification_still_rechecks_its_evidence(tmp_path, monkeypatch, fault):
    repo, order, request, root, owner, plan = cost_fixture(tmp_path, monkeypatch)
    entry, _ = supervision.seal_retry_verification_success(repo, request, order, owner.baseline)
    run = repo.get_run(root.name)
    run[FIELD]["phase"] = "preparing"
    if fault == "result":
        run[FIELD]["charged_seconds"] = 0.
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    if fault in {"source", "child"}:
        identifier = "run" if fault == "source" else root.name
        repo.upsert_run({**repo.get_run(identifier), "changed": True})
    elif fault == "plan":
        plan["planned_reserved_epochs"] = 99
    before, snapshot = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        supervision.load_retry_verification_budget(repo, request, order, entry["result"])
    assert repo.get_run(root.name) == before and _files(root) == snapshot
