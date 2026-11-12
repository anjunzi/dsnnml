"""Real retry budget transactions; numerical finalization proof is mocked here."""

import copy

import pytest

from dsnnml.service import tpe_delivery_recovery as recovery
from tests.service.test_tpe_multi_recovery_reservation import _next_generation


def _source(tmp_path, monkeypatch, exhausted=False):
    repository, source, target = _next_generation(tmp_path, monkeypatch)
    run = repository.get_run(source)
    run.update(tpe_publication={"phase": "published"}, tpe_publication_settlement={
        "version": "tpe-publication-settlement-v1", "phase": "published", "settlement_performed": True,
        "charged_seconds": 40., "remaining_seconds": 80., "reserved_epochs": 2})
    before_run = {**copy.deepcopy(run), "status": "running"}
    run["tpe_finalization"] = dict(version="tpe-finalization-v1", phase="failed", before_run=before_run,
        charged_seconds=120. if exhausted else 45., remaining_seconds=0. if exhausted else 75.,
        reserved_epochs=2, run_success_authorized=False)
    with repository._connect() as connection:
        repository._upsert_run(connection, run)
    return repository, source, target


@pytest.mark.parametrize("exhausted", [False, True])
def test_finalization_source_retry_charges_latest_cost_not_publication(tmp_path, monkeypatch, exhausted):
    repository, source, target = _source(tmp_path, monkeypatch, exhausted)
    original = copy.deepcopy(repository.get_run(source))
    clock = [0.]
    monkeypatch.setattr(recovery.time, "monotonic", lambda: clock[0])

    def proof(*args, **kwargs):
        assert not exhausted, "exhausted finalization must be rejected before numerical verification"
        clock[0] = 2.
        return dict(charged_seconds=45., remaining_seconds=75., reserved_epochs=2)

    monkeypatch.setattr(recovery, "inspect_multi_delivery_recovery", proof)
    if exhausted:
        child = copy.deepcopy(repository.get_run(target))
        with pytest.raises(ValueError, match="source bill with remaining budget"):
            recovery.reserve_multi_delivery_recovery(repository, tmp_path, source, target)
        assert repository.get_run(target) == child and repository.get_run(source) == original
        return
    result = recovery.reserve_multi_delivery_recovery(repository, tmp_path, source, target)
    assert result["charged_seconds"] == 47. and result["remaining_seconds"] == 73.
    assert result["reserved_epochs"] == 2 and not result["recovery_authorized"]
    assert repository.get_run(source) == original


@pytest.mark.parametrize("fault", ["canceled", "completed", "missing", "nested", "completion",
                                   "publication_changed", "nan_budget", "boolean_budget"])
def test_invalid_finalization_never_falls_back_to_earlier_publication(tmp_path, monkeypatch, fault):
    repository, source, target = _source(tmp_path, monkeypatch)
    run = repository.get_run(source)
    cost = run["tpe_finalization"]
    if fault in {"canceled", "completed"}:
        cost["phase"] = fault
    elif fault == "missing":
        run["tpe_finalization"] = None
    elif fault == "nested":
        cost["before_run"]["tpe_finalization"] = {}
    elif fault == "completion":
        run["tpe_completion"] = {}
    elif fault == "publication_changed":
        run["tpe_publication_settlement"]["charged_seconds"] += 1
    else:
        cost["remaining_seconds"] = float("nan") if fault == "nan_budget" else True
    with repository._connect() as connection:
        repository._upsert_run(connection, run)
    before = repository.get_run(target)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid finalization source reached numerical verification")

    monkeypatch.setattr(recovery, "inspect_multi_delivery_recovery", forbidden)
    with pytest.raises(ValueError):
        recovery.reserve_multi_delivery_recovery(repository, tmp_path, source, target)
    assert repository.get_run(target) == before


@pytest.mark.parametrize("receipt", ["valid", "missing", "changed", "missing_run", "changed_run", "status"])
def test_finalization_source_supervision_requires_closure_binding(tmp_path, monkeypatch, receipt):
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.tpe_delivery_preparation_supervision import (
        MultiTPEDeliveryPreparationStopRecorder,
    )
    from dsnnml.service.tpe_journal import _bytes
    from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order

    repository, source, target = _source(tmp_path, monkeypatch)
    run = repository.get_run(source)
    entry = dict(version="tpe-failure-completion-v1", run_id=source,
                 before_run={**run, "status": "running"}, finished_at="2026-10-21T00:00:00+00:00",
                 error="verified finalization fault", terminal_status="failed")
    run.update(finished_at=entry["finished_at"], error=entry["error"])
    with repository._connect() as connection:
        repository._upsert_run(connection, run)
    (tmp_path / source / "status.json").write_bytes(_bytes(run))
    directory = tmp_path / source / "tpe-finalization-failure-completion"
    directory.mkdir()
    if receipt != "missing":
        if receipt == "changed":
            entry["before_run"]["tpe_finalization"]["remaining_seconds"] -= 1
        (directory / "entry.json").write_bytes(_bytes(entry))
        if receipt != "missing_run":
            (directory / "run.json").write_bytes(_bytes(
                {**run, "error": "changed snapshot"} if receipt == "changed_run" else run))
    if receipt == "status":
        (tmp_path / source / "status.json").write_bytes(_bytes({**run, "error": "changed replica"}))
    order = repository.get_run_with_order(target)["order"]
    context = prepare_multi_tpe_order(order, tmp_path / target, target)["context"]
    request = NodeExecutionRequest(f"{target}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    before = repository.get_run(target)
    if receipt == "valid":
        owner = MultiTPEDeliveryPreparationStopRecorder(repository, request, order, stage="verification")
        assert owner.baseline["authorities"][-2]["run"]["tpe_finalization"]["remaining_seconds"] == 75.
    else:
        with pytest.raises((ValueError, OSError)):
            MultiTPEDeliveryPreparationStopRecorder(repository, request, order, stage="verification")
    assert repository.get_run(target) == before
