"""Single-seed completion must not commit after exhausting its inherited budget.

Real repository, acceptance, file publication and transaction; delivery numerics
are simulated. The clock advances without sleeping, training or dispatching.
"""

from types import SimpleNamespace

import pytest

from dsnnml.service import tpe_cnn_execution, tpe_completion
from dsnnml.service.tpe_journal import _bytes
from tests.service.test_tpe_completion import published
from tests.service.test_tpe_completion_transaction import files


@pytest.mark.parametrize("point", ["first_proof", "final_proof", "transaction"])
@pytest.mark.parametrize("caller_deadline", [False, True])
def test_inherited_budget_exhaustion_prevents_success(tmp_path, monkeypatch, point, caller_deadline):
    repository, _, root, bill = published(tmp_path, monkeypatch)
    original_run = repository.get_run(root.name)
    original_card = (root / "card.json").read_bytes()
    clock = [0.]
    monkeypatch.setattr(tpe_cnn_execution, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    acceptance = tpe_completion.evaluate_acceptance
    calls = []

    def spend_in_proof(*args, **kwargs):
        result = acceptance(*args, **kwargs)
        calls.append(True)
        if ((point == "first_proof" and len(calls) == 1)
                or (point == "final_proof" and len(calls) == 2)):
            clock[0] = bill["remaining_seconds"] + 1.
        return result

    monkeypatch.setattr(tpe_completion, "evaluate_acceptance", spend_in_proof)
    upsert = repository._upsert_run

    def spend_in_transaction(connection, run):
        upsert(connection, run)
        if point == "transaction" and run.get("status") == "succeeded":
            clock[0] = bill["remaining_seconds"] + 1.

    monkeypatch.setattr(repository, "_upsert_run", spend_in_transaction)
    token = tpe_cnn_execution._Deadline(bill["remaining_seconds"], None) if caller_deadline else None
    with pytest.raises(TimeoutError, match="cooperative time budget exhausted"):
        tpe_completion.complete_tpe_run(repository, tmp_path, root.name, cancellation_token=token)
    current = repository.get_run(root.name)
    assert current["status"] == "running" and "tpe_completion" not in current
    assert current["tpe_publication_settlement"] == original_run["tpe_publication_settlement"]
    assert (root / "card.json").read_bytes() == original_card


@pytest.mark.parametrize("remaining", [None, True, 0, -1, float("nan"), float("inf"), 3601])
def test_invalid_publication_remainder_never_enters_proof(tmp_path, monkeypatch, remaining):
    repository, _, root, bill = published(tmp_path, monkeypatch)
    run = repository.get_run(root.name)
    bill["remaining_seconds"] = remaining
    run["tpe_publication_settlement"]["remaining_seconds"] = remaining
    with repository._connect() as connection:
        repository._upsert_run(connection, run)

    def forbidden(*args, **kwargs):
        raise AssertionError("invalid budget reached numerical proof")

    monkeypatch.setattr(tpe_completion, "load_published_tpe_delivery", forbidden)
    with pytest.raises(ValueError, match="finite positive"):
        tpe_completion.complete_tpe_run(repository, tmp_path, root.name)
    assert not (root / "tpe-completion").exists()
    assert repository.get_run(root.name)["status"] == "running"


def test_failed_first_proof_cannot_obtain_a_fresh_attempt_budget(tmp_path, monkeypatch):
    repository, _, root, bill = published(tmp_path, monkeypatch)
    clock = [0.]
    monkeypatch.setattr(tpe_cnn_execution, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    acceptance = tpe_completion.evaluate_acceptance
    calls = []

    def exhaust_first_proof(*args, **kwargs):
        result = acceptance(*args, **kwargs)
        calls.append(True)
        clock[0] = bill["remaining_seconds"] + 1.
        return result

    monkeypatch.setattr(tpe_completion, "evaluate_acceptance", exhaust_first_proof)
    token = tpe_cnn_execution._Deadline(bill["remaining_seconds"], None)
    with pytest.raises(TimeoutError):
        tpe_completion.complete_tpe_run(repository, tmp_path, root.name, cancellation_token=token)
    assert len(calls) == 1
    with pytest.raises(ValueError, match="consumed|unconfirmed"):
        tpe_completion.complete_tpe_run(repository, tmp_path, root.name)
    assert len(calls) == 1
    assert repository.get_run(root.name)["status"] == "running"


@pytest.mark.parametrize("point", ["repository_read", "split_proofs"])
def test_entry_clock_is_not_restarted_after_reads_or_between_proofs(tmp_path, monkeypatch, point):
    repository, _, root, bill = published(tmp_path, monkeypatch)
    clock = [0.]
    monkeypatch.setattr(tpe_cnn_execution, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    read = repository.get_run_with_order
    acceptance = tpe_completion.evaluate_acceptance

    def slow_read(run_id):
        result = read(run_id)
        if point == "repository_read":
            clock[0] = bill["remaining_seconds"] + 1.
        return result

    def slow_proof(*args, **kwargs):
        result = acceptance(*args, **kwargs)
        if point == "split_proofs":
            clock[0] += bill["remaining_seconds"] * .6
        return result

    monkeypatch.setattr(repository, "get_run_with_order", slow_read)
    monkeypatch.setattr(tpe_completion, "evaluate_acceptance", slow_proof)
    with pytest.raises(TimeoutError, match="cooperative time budget exhausted"):
        tpe_completion.complete_tpe_run(repository, tmp_path, root.name)
    assert repository.get_run(root.name)["status"] == "running"


def test_success_accounts_both_proofs_and_readonly_replay_does_not_rebill(tmp_path, monkeypatch):
    repository, _, root, bill = published(tmp_path, monkeypatch)
    before = repository.get_run(root.name)
    clock = [0.]
    monkeypatch.setattr(tpe_cnn_execution, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    acceptance = tpe_completion.evaluate_acceptance

    def measured_proof(*args, **kwargs):
        result = acceptance(*args, **kwargs)
        clock[0] += 3.
        return result

    monkeypatch.setattr(tpe_completion, "evaluate_acceptance", measured_proof)
    final, reused = tpe_completion.complete_tpe_run(repository, tmp_path, root.name)
    assert not reused and final["status"] == "succeeded"
    cost = final["tpe_completion"]["finalization"]
    assert cost["phase"] == "completed"
    assert cost["elapsed_seconds"] == 6.
    assert cost["charged_seconds"] == bill["charged_seconds"] + 6.
    assert cost["remaining_seconds"] == bill["remaining_seconds"] - 6.
    assert cost["reserved_epochs"] == bill["reserved_epochs"]
    assert cost["time_scope"] == "through_final_evidence_check"
    assert final["tpe_publication_settlement"] == before["tpe_publication_settlement"]
    snapshots = files(root)
    clock[0] += 1000.
    assert tpe_completion.load_completed_tpe_run(repository, tmp_path, root.name)["run"] == final
    assert tpe_completion.complete_tpe_run(repository, tmp_path, root.name) == (final, True)
    assert repository.get_run(root.name) == final and files(root) == snapshots


def test_ordinary_status_writer_cannot_forge_or_erase_finalization_claim(tmp_path, monkeypatch):
    repository, _, root, _ = published(tmp_path, monkeypatch)
    original = repository.get_run(root.name)
    claim = {"version": "tpe-finalization-v1", "phase": "finalizing", "run_id": root.name,
             "run_success_authorized": False}
    repository.upsert_run({**original, "tpe_finalization": claim})
    assert "tpe_finalization" not in repository.get_run(root.name)
    # Simulate the owning transaction; public status writers have no such authority.
    with repository._connect() as connection:
        repository._upsert_run(connection, {**original, "tpe_finalization": claim})
    repository.upsert_run(original)
    assert repository.get_run(root.name)["tpe_finalization"] == claim
    repository.upsert_run({**original, "tpe_finalization": {**claim, "phase": "completed"}})
    assert repository.get_run(root.name)["tpe_finalization"] == claim


@pytest.mark.parametrize("fault", ["charged_seconds", "remaining_seconds", "epoch_type", "source_bill"])
def test_completed_cost_is_revalidated_even_when_all_replicas_agree(tmp_path, monkeypatch, fault):
    repository, _, root, _ = published(tmp_path, monkeypatch)
    final, _ = tpe_completion.complete_tpe_run(repository, tmp_path, root.name)
    entry = final["tpe_completion"]
    cost = entry["finalization"]
    if fault == "epoch_type":
        cost["reserved_epochs"] = float(cost["reserved_epochs"])
    elif fault == "source_bill":
        cost["source_bill_sha256"] = "0" * 64
    else:
        cost[fault] += 1.
    changed = tpe_completion._final_run(entry)
    with repository._connect() as connection:
        repository._upsert_run(connection, changed)
    (root / "tpe-completion/entry.json").write_bytes(_bytes(entry))
    (root / "tpe-completion/run.json").write_bytes(_bytes(changed))
    snapshot = files(root)
    with pytest.raises(ValueError, match="accounting"):
        tpe_completion.load_completed_tpe_run(repository, tmp_path, root.name)
    assert files(root) == snapshot and repository.get_run(root.name) == changed
