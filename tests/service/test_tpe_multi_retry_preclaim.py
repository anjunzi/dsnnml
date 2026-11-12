"""Vector no-start settlement guards; synthetic numerical contents."""

import pytest

from dsnnml.service import tpe_retry_preparation_supervision as preparation
from dsnnml.service import tpe_retry_supervision as supervision
from dsnnml.service.tpe_retry_reservation import FIELD
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_retry_import import import_fixture
from tests.service.test_tpe_supervision import simulated_stop


def setup(tmp_path, monkeypatch, claimed=False, upper=3.):
    repo, order, request, root, importer, _, numerical, _ = import_fixture(tmp_path, monkeypatch)
    preparation.seal_multi_retry_import_success(repo, request, order, importer.baseline)
    owner = supervision.MultiTPERetryStopRecorder(repo, request, order, repo.get_run(root.name)[FIELD])
    owner.arm()
    stop = simulated_stop()
    stop["elapsed_seconds"] = upper
    owner.record(stop)
    if claimed:
        run = repo.get_run(root.name)
        with repo._connect() as connection:
            repo._upsert_run(connection, {**run, FIELD: {**owner.prepared, "phase": "executing"}})
    monkeypatch.setattr(preparation, "_historical_import_evidence", lambda *args: "synthetic-journal")
    return repo, order, request, root, owner.prepared, numerical


@pytest.mark.parametrize("claimed", [False, True])
@pytest.mark.parametrize("upper", [3., 150.])
def test_vector_no_start_bill_is_conservative_and_not_completion(tmp_path, monkeypatch, claimed, upper):
    repo, order, request, root, ready, _ = setup(tmp_path, monkeypatch, claimed, upper)
    before, files = repo.get_run(root.name), _files(root)
    flags = {"interrupted": True} if claimed else {"preclaim": True}
    saved, reused = supervision.settle_multi_retry_supervision(repo, request, order, ready, **flags)
    assert not reused and not saved["recovery_authorized"]
    assert saved["phase"] == ("claimed_unstarted" if claimed else "preclaim_stopped")
    assert saved["charged_seconds"] == ready["charged_seconds"] + upper
    assert saved["remaining_seconds"] == max(0., ready["remaining_seconds"] - upper)
    assert saved["reserved_epochs"] == ready["reserved_epochs"]
    assert supervision.settle_multi_retry_supervision(repo, request, order, ready, **flags) == (saved, True)
    assert repo.get_run(root.name) == {**before, "tpe_supervised_settlement": saved} and _files(root) == files


@pytest.mark.parametrize("claimed", [False, True])
@pytest.mark.parametrize("fault", ["source", "numeric", "receipt", "terminal"])
def test_vector_no_start_proof_rejects_missing_or_changed_evidence(tmp_path, monkeypatch, claimed, fault):
    repo, order, request, root, ready, numerical = setup(tmp_path, monkeypatch, claimed)
    if fault == "source":
        repo.upsert_run({**repo.get_run("run"), "changed": True})
    elif fault == "numeric":
        numerical[0][0]["changed"] = True
    elif fault == "receipt":
        (root / "tpe-retry-supervised-exit.json").write_text("{}")
    else:
        (root / "tpe").mkdir(exist_ok=True)
        (root / "tpe/retry-terminal.json").write_text("{}")
    before, files = repo.get_run(root.name), _files(root)
    flags = {"interrupted": True} if claimed else {"preclaim": True}
    with pytest.raises(ValueError):
        supervision.settle_multi_retry_supervision(repo, request, order, ready, **flags)
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("flags", [{"interrupted": 1}, {"preclaim": True, "interrupted": True}, {"interrupted": True, "uncommitted": True}])
def test_vector_modes_are_explicit_exclusive_booleans(flags):
    with pytest.raises(ValueError, match="mutually exclusive"):
        supervision.settle_multi_retry_supervision(None, None, None, None, **flags)
