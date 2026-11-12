"""Protected import cost commits, real SQLite and simulated numerical fixtures."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service.tpe_retry_reservation import FIELD
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_import_cost import import_fixture


@pytest.mark.parametrize("upper", [7., 150.])
def test_import_seal_preserves_verification_and_is_idempotent_not_dispatch(tmp_path, monkeypatch, upper):
    repo, order, request, root, owner, verification, _, _ = import_fixture(tmp_path, monkeypatch, upper)
    before, snapshot = repo.get_run(root.name), _files(root)
    repo.upsert_run({**before, supervision.SUCCESS: {"forged": True}})
    assert repo.get_run(root.name) == before
    entry, reused = supervision.seal_retry_import_success(repo, request, order, owner.baseline)
    assert not reused and entry["result"] == before[FIELD]
    assert entry["report"]["charged_seconds"] == verification["report"]["charged_seconds"] + upper
    assert entry["report"]["remaining_seconds"] == max(0., verification["report"]["remaining_seconds"] - upper)
    assert entry["report"]["settlement_performed"] and not entry["dispatch_authorized"]
    assert supervision.seal_retry_import_success(repo, request, order, owner.baseline) == (entry, True)
    for proposed in (before, {**before, supervision.SUCCESS: None}, {**before, supervision.SUCCESS: {"forged": True}}):
        repo.upsert_run(proposed)
        assert repo.get_run(root.name)[supervision.SUCCESS] == {"verification": verification, "preparation": entry}
    assert supervision.load_retry_verification_budget(repo, request, order, verification["result"]) == verification["report"]
    assert repo.get_run(root.name)[FIELD] == before[FIELD] and _files(root) == snapshot


@pytest.mark.parametrize("fault", ["source", "child", "rollback", "cancel", "cancel_after_write"])
def test_import_seal_rejects_race_and_rolls_back(tmp_path, monkeypatch, fault):
    repo, order, request, root, owner, verification, _, _ = import_fixture(tmp_path, monkeypatch)
    inspect = supervision.inspect_retry_import_cost
    if fault in {"source", "child"}:
        def changed(*args, **kwargs):
            result = inspect(*args, **kwargs)
            identifier = "run" if fault == "source" else root.name
            repo.upsert_run({**repo.get_run(identifier), "changed": True})
            return result
        monkeypatch.setattr(supervision, "inspect_retry_import_cost", changed)
    elif fault == "rollback":
        upsert = repo._upsert_run
        def rollback(connection, value):
            upsert(connection, value)
            raise RuntimeError("injected import ledger rollback")
        monkeypatch.setattr(repo, "_upsert_run", rollback)

    class CancelAt:
        def raise_if_requested(self, point):
            expected = "tpe_retry_import_before_commit" if fault == "cancel_after_write" else "tpe_retry_import_seal"
            if fault.startswith("cancel") and point == expected:
                raise CancellationRequested("cancel import seal", point)

    snapshot = _files(root)
    with pytest.raises((ValueError, RuntimeError, CancellationRequested)):
        supervision.seal_retry_import_success(repo, request, order, owner.baseline, cancellation_token=CancelAt())
    assert repo.get_run(root.name)[supervision.SUCCESS] == {"verification": verification}
    assert _files(root) == snapshot


@pytest.mark.parametrize("fault", ["cost", "result", "numeric", "receipt", "verification"])
def test_import_seal_replay_revalidates_protected_evidence(tmp_path, monkeypatch, fault):
    repo, order, request, root, owner, _, numerical, _ = import_fixture(tmp_path, monkeypatch)
    supervision.seal_retry_import_success(repo, request, order, owner.baseline)
    run = repo.get_run(root.name)
    if fault in {"cost", "result", "verification"}:
        key = "verification" if fault == "verification" else "preparation"
        section = "result" if fault == "result" else "report"
        run[supervision.SUCCESS][key][section]["charged_seconds"] = 0.
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
    elif fault == "numeric":
        numerical[0][0]["changed"] = True
    else:
        (root / "tpe-retry-preparation-exit.json").write_text("{}")
    before, snapshot = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        supervision.seal_retry_import_success(repo, request, order, owner.baseline)
    assert repo.get_run(root.name) == before and _files(root) == snapshot
