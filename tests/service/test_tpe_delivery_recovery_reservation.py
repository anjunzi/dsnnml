"""Real SQLite recovery claims; numerical evidence is mocked only in this file."""

import copy
from concurrent.futures import ThreadPoolExecutor

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.order_repository import (
    AuthorityChangedError,
    OrderConflictError,
    ProductionOrderRepository,
)
from dsnnml.service.tpe_delivery_recovery import FIELD, reserve_delivery_recovery
from tests.service.test_tpe_retry_registration import child, root


def prepared(tmp_path, monkeypatch, depth=1):
    repository = ProductionOrderRepository(tmp_path)
    source = root(repository)
    for index in range(1, depth):
        parent = child(source, str(index))
        repository.reserve_retry(source=source, initial_run=parent)
        repository.upsert_run({**parent, "status": "failed"})
        source = repository.get_run_with_order(parent["job_id"])
    target = child(source, "delivery-recovery")
    repository.reserve_retry(source=source, initial_run=target)
    repository.upsert_run({**target, "status": "running"})
    bill = {"remaining_seconds": 100., "charged_seconds": 20., "reserved_epochs": 2}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._upsert_run(connection, {**source["run"], "tpe_export_settlement": bill})
    monkeypatch.setattr("dsnnml.service.tpe_delivery_recovery.inspect_delivery_recovery", lambda *a, **k: dict(bill))
    return repository, target["job_id"]


def _selected_finalization_source(tmp_path, monkeypatch):
    repository, target = prepared(tmp_path, monkeypatch)
    run = repository.get_run("root")
    run.update(tpe_selection_settlement={"phase": "selected", "settlement_performed": True},
               tpe_publication={"phase": "published"}, tpe_publication_settlement={
                   "phase": "published", "settlement_performed": True,
                   "charged_seconds": 40., "remaining_seconds": 80., "reserved_epochs": 2})
    original = {**copy.deepcopy(run), "status": "running"}
    run["tpe_finalization"] = dict(version="tpe-finalization-v1", phase="failed", before_run=original,
        charged_seconds=45., remaining_seconds=75., reserved_epochs=2, run_success_authorized=False)
    with repository._connect() as connection:
        repository._upsert_run(connection, run)
    return repository, target


@pytest.mark.parametrize("exhausted", [False, True])
def test_selected_finalization_claim_uses_latest_cost_without_refunding(tmp_path, monkeypatch, exhausted):
    from dsnnml.service import tpe_delivery_recovery as recovery

    repository, target = _selected_finalization_source(tmp_path, monkeypatch)
    run = repository.get_run("root")
    if exhausted:
        run["tpe_finalization"].update(charged_seconds=120., remaining_seconds=0.)
        with repository._connect() as connection:
            repository._upsert_run(connection, run)
    clock = [0.]
    monkeypatch.setattr(recovery.time, "monotonic", lambda: clock[0])

    def proof(*args, **kwargs):
        assert not exhausted, "exhausted finalization must not reach numerical verification"
        clock[0] = 2.
        return dict(charged_seconds=45., remaining_seconds=75., reserved_epochs=2)

    monkeypatch.setattr(recovery, "inspect_delivery_recovery", proof)
    before = repository.get_run(target)
    if exhausted:
        with pytest.raises(ValueError, match="source bill with remaining budget"):
            reserve_delivery_recovery(repository, tmp_path, "root", target)
        assert repository.get_run(target) == before
    else:
        result = reserve_delivery_recovery(repository, tmp_path, "root", target)
        assert result["charged_seconds"] == 47. and result["remaining_seconds"] == 73.
        assert result["reserved_epochs"] == 2 and not result["recovery_authorized"]
    assert repository.get_run("root") == run


@pytest.mark.parametrize("fault", ["canceled", "completed", "missing", "nested", "completion",
                                   "publication_changed", "nan_budget", "boolean_budget", "unselected", "contract"])
def test_selected_finalization_cannot_fall_back_to_earlier_cost(tmp_path, monkeypatch, fault):
    from dsnnml.service import tpe_delivery_recovery as recovery

    repository, target = _selected_finalization_source(tmp_path, monkeypatch)
    run = repository.get_run("root")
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
    elif fault == "unselected":
        run.pop("tpe_selection_settlement")
    elif fault == "contract":
        cost["before_run"]["internal_execution_contract"] = "unqualified"
    else:
        cost["remaining_seconds"] = float("nan") if fault == "nan_budget" else True
    with repository._connect() as connection:
        repository._upsert_run(connection, run)
    before = repository.get_run(target)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid finalization reached numerical verification")

    monkeypatch.setattr(recovery, "inspect_delivery_recovery", forbidden)
    with pytest.raises(ValueError):
        reserve_delivery_recovery(repository, tmp_path, "root", target)
    assert repository.get_run(target) == before


def test_grandparent_change_cannot_commit_recovery_reservation(tmp_path, monkeypatch):
    repository, child_id = prepared(tmp_path, monkeypatch, depth=2)
    source_id = repository.get_run(child_id)["source_job_id"]
    def inspect(*args, **kwargs):
        repository.upsert_run({**repository.get_run("root"), "status": "canceled"})
        return {"remaining_seconds": 100., "charged_seconds": 20., "reserved_epochs": 2}
    monkeypatch.setattr("dsnnml.service.tpe_delivery_recovery.inspect_delivery_recovery", inspect)
    with pytest.raises(AuthorityChangedError):
        reserve_delivery_recovery(repository, tmp_path, source_id, child_id)
    assert repository.get_run(child_id)[FIELD]["phase"] == "verifying"


@pytest.mark.parametrize("orphan", [False, True])
def test_ambiguous_or_orphan_source_bill_cannot_claim_recovery(tmp_path, monkeypatch, orphan):
    repository, child_id = prepared(tmp_path, monkeypatch)
    source = repository.get_run("root")
    if orphan:
        source.pop("tpe_export_settlement")
        source["tpe_recovery_export_settlement"] = {"remaining_seconds": 100.}
    else:
        source[FIELD] = {"phase": "exported"}
        source["tpe_recovery_export_settlement"] = {"remaining_seconds": 1.}
    with repository._connect() as connection:
        repository._upsert_run(connection, source)
    with pytest.raises(ValueError, match="ambiguous export accounting"):
        reserve_delivery_recovery(repository, tmp_path, "root", child_id)
    assert FIELD not in repository.get_run(child_id)


def test_protected_single_use_cumulative_recovery_budget(tmp_path, monkeypatch):
    repository, child_id = prepared(tmp_path, monkeypatch)
    original = repository.get_run(child_id)
    repository.upsert_run({**original, FIELD: {"phase": "reserved"}})
    assert FIELD not in repository.get_run(child_id)
    result = reserve_delivery_recovery(repository, tmp_path, "root", child_id)
    assert result["charged_seconds"] == 20. + result["verification_elapsed_seconds"]
    assert result["remaining_seconds"] == 100. - result["verification_elapsed_seconds"]
    assert result["reserved_epochs"] == 2 and not result["recovery_authorized"]
    repository.upsert_run({**original, FIELD: None})
    assert repository.get_run(child_id)[FIELD] == result
    with pytest.raises(OrderConflictError):
        reserve_delivery_recovery(repository, tmp_path, "root", child_id)


@pytest.mark.parametrize("conflict", ["orphan", "tpe_export_settlement", "tpe_recovery_export_settlement",
                                     "tpe_publication", "tpe_publication_settlement"])
def test_preparation_bill_must_have_unambiguous_owner(tmp_path, monkeypatch, conflict):
    repository, child_id = prepared(tmp_path, monkeypatch)
    source = repository.get_run("root")
    source.pop("tpe_export_settlement")
    source.update(tpe_preparation_settlement={"remaining_seconds": 50.}, tpe_delivery_recovery={"phase": "preparing"})
    if conflict == "orphan":
        source.pop(FIELD)
    else:
        source[conflict] = {}
    with repository._connect() as connection:
        repository._upsert_run(connection, source)
    with pytest.raises(ValueError, match="ambiguous preparation accounting"):
        reserve_delivery_recovery(repository, tmp_path, "root", child_id)
    assert FIELD not in repository.get_run(child_id)


@pytest.mark.parametrize("remaining", [0., -1., float("nan"), True])
def test_unusable_preparation_budget_rejected_before_claim(tmp_path, monkeypatch, remaining):
    repository, child_id = prepared(tmp_path, monkeypatch)
    source = repository.get_run("root")
    source.pop("tpe_export_settlement")
    source.update(tpe_delivery_recovery={"phase": "verification_failed"},
                  tpe_preparation_settlement={"remaining_seconds": remaining, "charged_seconds": 120.,
                                              "reserved_epochs": 2, "settlement_performed": True})
    with repository._connect() as connection:
        repository._upsert_run(connection, source)
    before = repository.get_run(child_id)

    def forbidden(*args, **kwargs):
        pytest.fail("unusable source budget must be rejected before numerical inspection")

    monkeypatch.setattr("dsnnml.service.tpe_delivery_recovery.inspect_delivery_recovery", forbidden)
    with pytest.raises(ValueError, match="remaining budget"):
        reserve_delivery_recovery(repository, tmp_path, "root", child_id)
    assert repository.get_run(child_id) == before and FIELD not in before


def test_recovery_competition_verifies_only_once(tmp_path, monkeypatch):
    repository, child_id = prepared(tmp_path, monkeypatch)
    inspections = []
    def inspect(*args, **kwargs):
        inspections.append(True)
        return {"remaining_seconds": 100., "charged_seconds": 20., "reserved_epochs": 2}
    monkeypatch.setattr("dsnnml.service.tpe_delivery_recovery.inspect_delivery_recovery", inspect)
    def reserve(_):
        try:
            return reserve_delivery_recovery(ProductionOrderRepository(tmp_path), tmp_path, "root", child_id)
        except OrderConflictError:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(reserve, range(2)))
    assert len(inspections) == sum(item is not None for item in results) == 1
    assert repository.get_run(child_id)[FIELD]["phase"] == "reserved"


@pytest.mark.parametrize("cancel", [False, True])
def test_failed_or_canceled_verification_remains_consumed(tmp_path, monkeypatch, cancel):
    repository, child_id = prepared(tmp_path, monkeypatch)
    token = CancellationToken()
    def inspect(*args, **kwargs):
        if cancel:
            token.request("cancel owned recovery verification")
            kwargs["cancellation_token"].raise_if_requested("test_recovery")
        raise ValueError("invalid selected checkpoint")
    monkeypatch.setattr("dsnnml.service.tpe_delivery_recovery.inspect_delivery_recovery", inspect)
    with pytest.raises(CancellationRequested if cancel else ValueError):
        reserve_delivery_recovery(repository, tmp_path, "root", child_id, cancellation_token=token)
    state = repository.get_run(child_id)[FIELD]
    assert state["phase"] == "verification_failed" and state["verification_elapsed_seconds"] >= 0
    with pytest.raises(OrderConflictError):
        reserve_delivery_recovery(repository, tmp_path, "root", child_id)


def test_recovery_settlement_failure_preserves_verifying_claim(tmp_path, monkeypatch):
    repository, child_id = prepared(tmp_path, monkeypatch)
    original = repository._upsert_run
    def fail(connection, info):
        original(connection, info)
        if info[FIELD]["phase"] != "verifying":
            raise OSError("recovery settlement failed")
    monkeypatch.setattr(repository, "_upsert_run", fail)
    with pytest.raises(OSError) as error:
        reserve_delivery_recovery(repository, tmp_path, "root", child_id)
    assert "settlement failed" in error.value.tpe_delivery_recovery_settlement_error
    assert repository.get_run(child_id)[FIELD]["phase"] == "verifying"
    with pytest.raises(OrderConflictError):
        reserve_delivery_recovery(repository, tmp_path, "root", child_id)


@pytest.mark.parametrize("kind", ["preparation", "export", "publication"])
@pytest.mark.parametrize("fault", [None, "missing", "uncommitted", "version", "ledger", "orphan_publication"])
def test_sealed_source_selects_latest_bill_without_downgrading(kind, fault):
    from dsnnml.service.tpe_delivery_recovery import _source_bill_field

    fields = {"preparation": "tpe_preparation_settlement", "export": "tpe_recovery_export_settlement",
              "publication": "tpe_publication_settlement"}
    versions = {"preparation": "tpe-preparation-settlement-v1", "export": "tpe-recovery-export-settlement-v1",
                "publication": "tpe-publication-settlement-v1"}
    field = fields[kind]
    run = {FIELD: {"phase": "preparation_failed" if kind == "preparation" else "exported"},
           "tpe_preparation_success": {"verification": {"synthetic": True}},
           field: {"version": versions[kind], "settlement_performed": True}}
    if kind != "preparation":
        run["tpe_preparation_success"]["preparation"] = {"synthetic": True}
    if kind == "publication":
        run["tpe_publication"] = {"phase": "failed"}
        run["tpe_recovery_export_settlement"] = {"version": versions["export"], "settlement_performed": True}
    if fault == "missing":
        run.pop(field)
    elif fault == "uncommitted":
        run[field]["settlement_performed"] = False
    elif fault == "version":
        run[field]["version"] = "wrong"
    elif fault == "ledger":
        run["tpe_preparation_success"]["unknown"] = {}
    elif fault == "orphan_publication":
        run.pop("tpe_publication", None)
        run["tpe_publication_settlement"] = {"version": versions["publication"], "settlement_performed": True}
    if fault:
        with pytest.raises(ValueError):
            _source_bill_field(run)
    else:
        # Selection alone does not authenticate these synthetic bill contents.
        assert _source_bill_field(run) == field
