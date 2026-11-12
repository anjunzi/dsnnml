"""Vector failed-stage ledger transactions with synthetic numerical evidence."""

import copy

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_delivery_recovery
from dsnnml.service.tpe_delivery_preparation_supervision import (
    SETTLEMENT,
    MultiTPEDeliveryPreparationStopRecorder,
    inspect_multi_delivery_preparation_settlement,
    settle_multi_delivery_preparation_supervision,
)
from dsnnml.service.tpe_delivery_recovery import FIELD
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_delivery_preparation_supervision import setup
from tests.service.test_tpe_queue import _StopAt
from tests.service.test_tpe_supervision import simulated_stop


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("mode", ["failed", "interrupted"])
@pytest.mark.parametrize("cancel_commit", [False, True])
@pytest.mark.parametrize("close_after", [False, True])
def test_vector_failed_stage_upper_bound_is_preserved_once(tmp_path, monkeypatch, stage, mode, cancel_commit, close_after):
    repo, order, request, root = setup(tmp_path, "verification", multi=True)
    if close_after:
        from dsnnml.service.tpe_journal import _bytes

        (root / "order.json").write_bytes(_bytes(order))
        (root / "status.json").write_bytes(_bytes(repo.get_run(request.runtime.run_id)))
    evidence = dict(charged_seconds=10., remaining_seconds=110., reserved_epochs=2)
    monkeypatch.setattr(tpe_delivery_recovery, "inspect_multi_delivery_recovery",
                        lambda *a, **k: copy.deepcopy(evidence))
    key = request.runtime.run_id
    claim = dict(version="tpe-delivery-recovery-reservation-v1", phase="verifying",
                 source_run_id="run", child_run_id=key, recovery_authorized=False)
    if stage == "preparation":
        ready = {**claim, "phase": "reserved", "evidence": evidence, "verification_elapsed_seconds": 2.,
                 "charged_seconds": 12., "remaining_seconds": 108., "reserved_epochs": 2}
        with repo._connect() as connection:
            repo._upsert_run(connection, {**repo.get_run(key), FIELD: ready})
        claim = {**ready, "phase": "preparing"}
    owner = MultiTPEDeliveryPreparationStopRecorder(repo, request, order, stage=stage)
    owner.arm()
    if mode == "failed":
        claim.update(phase=stage + "_failed", error_type="OSError")
        claim[stage + "_elapsed_seconds"] = 3.
        if stage == "preparation":
            claim.update(charged_seconds=15., remaining_seconds=105., artifacts_may_exist=True)
    with repo._connect() as connection:
        repo._upsert_run(connection, {**repo.get_run(key), FIELD: claim})
    stop = simulated_stop()
    stop["elapsed_seconds"] = 5.
    stop["tree"]["exitcode"] = 94
    owner.record(stop)
    args = (repo, request, order, owner.baseline)
    options = dict(stage=stage, mode=mode)
    before = _files(root)
    report = inspect_multi_delivery_preparation_settlement(*args, **options)
    assert report["charged_seconds"] == (15. if stage == "verification" else 17.)
    assert report["remaining_seconds"] == 120. - report["charged_seconds"]
    assert report["reserved_epochs"] == 2 and not report["recovery_authorized"]
    assert not report["settlement_performed"] and _files(root) == before
    with pytest.raises(ValueError):
        settle_multi_delivery_preparation_supervision(*args, stage=stage, mode="complete")
    if cancel_commit:
        with pytest.raises(CancellationRequested):
            settle_multi_delivery_preparation_supervision(
                *args, **options, cancellation_token=_StopAt("tpe_before_preparation_settlement"))
        assert SETTLEMENT not in repo.get_run(key)
    saved, reused = settle_multi_delivery_preparation_supervision(*args, **options)
    assert not reused and saved == {**report, "settlement_performed": True}
    assert settle_multi_delivery_preparation_supervision(*args, **options) == (saved, True)
    assert repo.get_run(key)["status"] == "running" and _files(root) == before
    if close_after:
        from dsnnml.service.tpe_delivery_failure import inspect_multi_delivery_failure
        from dsnnml.service.tpe_failure_completion import close_multi_delivery_failure

        final, reused = close_multi_delivery_failure(repo, root.parent, key, error="owned preparation failure")
        assert not reused and final["status"] == "failed" and final[SETTLEMENT] == saved
        files = _files(root)
        proof = inspect_multi_delivery_failure(repo, root.parent, key, closed=True)
        assert proof["stage"] == stage and proof["charged_seconds"] == saved["charged_seconds"]
        assert close_multi_delivery_failure(repo, root.parent, key, error="owned preparation failure") == (final, True)
        assert _files(root) == files
        before = files
    evidence["charged_seconds"] += 1
    with pytest.raises(ValueError):
        if close_after:
            inspect_multi_delivery_failure(repo, root.parent, key, closed=True)
        else:
            settle_multi_delivery_preparation_supervision(*args, **options)
    assert repo.get_run(key)[SETTLEMENT] == saved and _files(root) == before
