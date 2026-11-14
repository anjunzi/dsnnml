"""Private CPU failure settlement; public Linux submission stays closed."""
import json
import sys

import pytest

from dsnnml.service import tpe_root_dispatch as root_dispatch
from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_linux_tpe_lifecycle import _queued_child
from tests.service.test_tpe_root_dispatch import _setup, _fail_publication
from tests.service.test_tpe_supervision import _partial_tpe_failure

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux private failure lifecycle")


@pytest.mark.parametrize("kind,stage", [
    ("training", "verification"), ("training", "preparation"),
    ("delivery", "verification"), ("delivery", "preparation")])
def test_failed_verification_or_import_preserves_ancestry_and_consumed_budget(tmp_path, monkeypatch, kind, stage):
    from dsnnml.service import tpe_training_dispatch as training, tpe_delivery_dispatch as delivery
    from tests.service.test_tpe_retry_preparation_supervision import _verification_failed, _preparation_failed
    from tests.service.test_tpe_delivery_reservation import _verification_failed_worker, _preparation_crash_worker
    repo, source = _setup(tmp_path, timeout_seconds=300)
    with monkeypatch.context() as patch:
        patch.setattr(root_dispatch, "_search_worker" if kind == "training" else "_publication_worker",
                      _partial_tpe_failure if kind == "training" else _fail_publication)
        assert execute_tpe_lifecycle(repo, tmp_path, source.name)["status"] == "failed"
    before, files = repo.get_run_with_order(source.name), _files(source)
    target = _queued_child(repo, tmp_path, source.name, kind + "-" + stage)
    worker = ({"verification": _verification_failed, "preparation": _preparation_failed} if kind == "training"
              else {"verification": _verification_failed_worker, "preparation": _preparation_crash_worker})[stage]
    with monkeypatch.context() as patch:
        patch.setattr(training if kind == "training" else delivery, "_" + stage + "_worker", worker)
        result = execute_tpe_lifecycle(repo, tmp_path, target.name)
    assert result["status"] == "failed"
    field = "tpe_retry_preparation_settlement" if kind == "training" else "tpe_preparation_settlement"
    bill = result[field]
    assert bill["stage"] == stage and bill["settlement_performed"] is True
    assert bill["recovery_authorized"] is False
    assert bill["phase"] == ("interrupted" if (kind, stage) == ("delivery", "preparation") else "failed")
    assert 0 < bill["charged_seconds"] < 300
    assert bill["remaining_seconds"] + bill["charged_seconds"] == pytest.approx(300., rel=0, abs=1e-9)
    assert bill["reserved_epochs"] >= 2
    assert "tpe_supervised_settlement" not in result and "tpe_publication" not in result
    assert repo.get_run_with_order(source.name) == before and _files(source) == files
    snapshots = _files(target)
    with pytest.raises(ValueError):
        execute_tpe_lifecycle(repo, tmp_path, target.name)
    assert _files(target) == snapshots and repo.get_run(target.name) == result


def test_exhausted_epoch_budget_refuses_retry_without_reset_or_training(tmp_path, monkeypatch):
    from dsnnml.service.tpe_retry_plan import plan_tpe_retry
    repo, source = _setup(tmp_path, max_reserved_epochs=2)
    monkeypatch.setattr(root_dispatch, "_search_worker", _partial_tpe_failure)
    assert execute_tpe_lifecycle(repo, tmp_path, source.name)["status"] == "failed"
    before, files = repo.get_run_with_order(source.name), _files(source)
    target = _queued_child(repo, tmp_path, source.name, "exhausted-epochs")
    target_before, target_files = repo.get_run(target.name), _files(target)
    with pytest.raises(TimeoutError, match="cumulative epoch budget"):
        plan_tpe_retry(repo, tmp_path, source.name, target.name)
    terminal = json.loads((source / "tpe/attempt-terminal.json").read_text())
    assert terminal["reserved_epochs"] == 2
    assert repo.get_run_with_order(source.name) == before and _files(source) == files
    assert repo.get_run(target.name) == target_before and _files(target) == target_files
