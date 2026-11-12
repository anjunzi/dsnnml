"""Vector recovery budget transactions; numerical proof explicitly mocked."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_delivery_recovery as recovery
from dsnnml.service.order_repository import OrderConflictError
from tests.service.test_tpe_multi_retry_registration import _source, _status
from tests.service.test_tpe_queue import _StopAt
from tests.service.test_tpe_retry_registration import child


def _prepared(tmp_path, monkeypatch, remaining=100.):
    repository, _, source = _source(tmp_path)
    bill = dict(charged_seconds=20., remaining_seconds=remaining, reserved_epochs=2)
    with repository._connect() as connection:
        repository._upsert_run(connection, {**source["run"], "tpe_export_settlement": bill})
    source = repository.get_run_with_order("run")
    target = child(source, "recovery")
    repository.reserve_retry(source=source, initial_run=target)
    _status(repository, tmp_path / target["job_id"], target, "running")
    monkeypatch.setattr(recovery, "inspect_multi_delivery_recovery", lambda *a, **k: dict(bill))
    return repository, target["job_id"]


@pytest.mark.parametrize("fault", ["proof", "cancel", "elapsed"])
def test_vector_verification_failure_consumes_claim(tmp_path, monkeypatch, fault):
    repository, target = _prepared(tmp_path, monkeypatch)
    token = None
    if fault == "proof":
        def fail(*args, **kwargs):
            raise ValueError("injected numerical proof refusal")
        monkeypatch.setattr(recovery, "inspect_multi_delivery_recovery", fail)
    elif fault == "cancel":
        token = _StopAt("tpe_before_delivery_recovery_reservation_commit")
    else:
        clock = [0.]
        monkeypatch.setattr(recovery.time, "monotonic", lambda: clock[0])
        def exhaust(*args, **kwargs):
            clock[0] = 101.
            return dict(charged_seconds=20., remaining_seconds=100., reserved_epochs=2)
        monkeypatch.setattr(recovery, "inspect_multi_delivery_recovery", exhaust)
    with pytest.raises((ValueError, CancellationRequested, TimeoutError)):
        recovery.reserve_multi_delivery_recovery(repository, tmp_path, "run", target, cancellation_token=token)
    claimed = repository.get_run(target)[recovery.FIELD]
    assert claimed["phase"] == "verification_failed" and not claimed["recovery_authorized"]
    assert claimed["verification_elapsed_seconds"] >= 0
    with pytest.raises(OrderConflictError):
        recovery.reserve_multi_delivery_recovery(repository, tmp_path, "run", target)
    assert repository.get_run(target)[recovery.FIELD] == claimed
    # Failure settlement requires a later owned stop, not a fabricated free budget.
    assert "remaining_seconds" not in claimed


@pytest.mark.parametrize("remaining", [0., -1., True, float("nan")])
def test_vector_bad_source_budget_never_claims(tmp_path, monkeypatch, remaining):
    repository, target = _prepared(tmp_path, monkeypatch, remaining)
    before = repository.get_run(target)
    with pytest.raises(ValueError):
        recovery.reserve_multi_delivery_recovery(repository, tmp_path, "run", target)
    assert repository.get_run(target) == before


def _next_generation(tmp_path, monkeypatch):
    repository, first = _prepared(tmp_path, monkeypatch)
    failed = {**repository.get_run(first), recovery.FIELD: {"phase": "failed"},
              "tpe_recovery_export_settlement": {
                  "charged_seconds": 35., "remaining_seconds": 85., "reserved_epochs": 2}}
    source = _status(repository, tmp_path / first, failed, "failed")
    target = child(source, "next")
    repository.reserve_retry(source=source, initial_run=target)
    _status(repository, tmp_path / target["job_id"], target, "running")
    return repository, first, target["job_id"]


def test_multigeneration_verification_uses_direct_source_budget(tmp_path, monkeypatch):
    repository, source, target = _next_generation(tmp_path, monkeypatch)
    clock = [0.]
    monkeypatch.setattr(recovery.time, "monotonic", lambda: clock[0])
    observed = []

    def proof(repo, root, source_id, child_id, **kwargs):
        observed.append((source_id, child_id))
        clock[0] = 3.
        return dict(repo.get_run(source_id)["tpe_recovery_export_settlement"])

    monkeypatch.setattr(recovery, "inspect_multi_delivery_recovery", proof)
    result = recovery.reserve_multi_delivery_recovery(repository, tmp_path, source, target)
    assert observed == [(source, target)]
    assert result["charged_seconds"] == 38. and result["remaining_seconds"] == 82.
    assert result["reserved_epochs"] == 2 and not result["recovery_authorized"]
    with pytest.raises(OrderConflictError):
        recovery.reserve_multi_delivery_recovery(repository, tmp_path, source, target)
    assert repository.get_run(target)[recovery.FIELD] == result


def test_multigeneration_verification_pins_distant_ancestor(tmp_path, monkeypatch):
    from dsnnml.service.order_repository import AuthorityChangedError

    repository, source, target = _next_generation(tmp_path, monkeypatch)
    observed = []

    def proof(repo, *args, **kwargs):
        observed.append(True)
        ancestor = repo.get_run("run")
        with repo._connect() as connection:
            repo._upsert_run(connection, {**ancestor, "error": "changed during proof"})
        return dict(repo.get_run(source)["tpe_recovery_export_settlement"])

    monkeypatch.setattr(recovery, "inspect_multi_delivery_recovery", proof)
    with pytest.raises(AuthorityChangedError):
        recovery.reserve_multi_delivery_recovery(repository, tmp_path, source, target)
    assert observed == [True]
    # No result may commit against stale ancestry, including failure settlement.
    assert repository.get_run(target)[recovery.FIELD]["phase"] == "verifying"


@pytest.mark.parametrize("remaining", [0., -1., True, float("nan")])
def test_multigeneration_bad_source_budget_never_claims(tmp_path, monkeypatch, remaining):
    repository, source, target = _next_generation(tmp_path, monkeypatch)
    run = repository.get_run(source)
    run["tpe_recovery_export_settlement"]["remaining_seconds"] = remaining
    with repository._connect() as connection:
        repository._upsert_run(connection, run)
    before = repository.get_run(target)
    with pytest.raises(ValueError, match="source bill with remaining budget"):
        recovery.reserve_multi_delivery_recovery(repository, tmp_path, source, target)
    assert repository.get_run(target) == before


def test_multigeneration_preparation_failure_requires_valid_source_proof(tmp_path, monkeypatch):
    repository, source, target = _next_generation(tmp_path, monkeypatch)
    run = repository.get_run(source)
    run["tpe_preparation_settlement"] = run.pop("tpe_recovery_export_settlement")
    with repository._connect() as connection:
        repository._upsert_run(connection, run)
    original_source = repository.get_run(source)

    def invalid(*args, **kwargs):
        raise ValueError("preparation source proof invalid")

    monkeypatch.setattr(recovery, "inspect_multi_delivery_recovery", invalid)
    with pytest.raises(ValueError, match="preparation source proof invalid"):
        recovery.reserve_multi_delivery_recovery(repository, tmp_path, source, target)
    assert repository.get_run(target)[recovery.FIELD]["phase"] == "verification_failed"
    assert repository.get_run(source) == original_source
