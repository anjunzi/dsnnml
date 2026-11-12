"""Deterministic finalization deadlines; proof is stubbed, not CPU acceptance."""

import pytest

from dsnnml.service import tpe_seed_finalization as finalization
from dsnnml.service.tpe_cnn_execution import _Deadline
from dsnnml.service.tpe_seed_completion import (
    COMPLETION_FIELD,
    FINALIZATION_FIELD,
    VERIFICATION_FIELD,
)
from tests.service.test_tpe_seed_authority import owned


@pytest.mark.parametrize("point", ["repository_read", "second_proof", "before_commit"])
def test_finalization_timeout_consumes_claim_without_success(tmp_path, monkeypatch, point):
    repository = owned(tmp_path)  # Format/SQLite fixture, not actual training.
    run = repository.get_run("child")
    bill = dict(phase="verified", settlement_performed=True, run_success_authorized=False,
                remaining_seconds=5., charged_seconds=10., reserved_epochs=9)
    with repository._connect() as connection:
        repository._upsert_run(connection, {**run, VERIFICATION_FIELD: bill})
    before = repository.get_run_with_order("child")
    clock, created, tokens = [0.], [], []

    class TestDeadline(_Deadline):
        def __init__(self, seconds, token):
            super().__init__(seconds, token)
            self.origin = clock[0]
            created.append(self)

        def elapsed(self):
            return clock[0] - self.origin

    monkeypatch.setattr(finalization, "_Deadline", TestDeadline)
    evidence = dict(summary={}, acceptance={"status": "not_requested"}, final_card={})

    def proof(*args, cancellation_token=None, **kwargs):
        tokens.append(cancellation_token)
        clock[0] += 3 if point == "second_proof" else 1
        cancellation_token.raise_if_requested("test_proof")
        return dict(evidence=evidence, settlement=bill)

    monkeypatch.setattr(finalization, "inspect_seeded_completion_verification", proof)
    get_record = repository.get_run_with_order
    if point == "repository_read":
        def slow_read(run_id):
            result = get_record(run_id)
            clock[0] = 6.
            return result
        monkeypatch.setattr(repository, "get_run_with_order", slow_read)
    if point == "before_commit":
        upsert = repository._upsert_run

        def late_commit(connection, value):
            upsert(connection, value)
            if value.get("status") == "succeeded":
                clock[0] = 6.
        monkeypatch.setattr(repository, "_upsert_run", late_commit)

    with pytest.raises(TimeoutError, match="cooperative time budget exhausted") as failure:
        finalization.finalize_verified_seeded_run(repository, tmp_path, "child")
    assert len(created) == 1 and created[0].origin == 0 and created[0].seconds == 5
    assert all(token is created[0] for token in tokens)
    assert len(tokens) == (0 if point == "repository_read" else 2)
    current = get_record("child")
    directory = tmp_path / "child/seeded-tpe-completion"
    if point == "repository_read":
        assert current == before and not directory.exists()
    else:
        report = current["run"][FINALIZATION_FIELD]
        assert report == failure.value.seeded_finalization
        assert report["phase"] == "failed" and report["elapsed_seconds"] == 6
        assert report["charged_seconds"] == 16 and report["remaining_seconds"] == 0
        assert current["run"]["status"] == "running" and COMPLETION_FIELD not in current["run"]
        assert current["run"][VERIFICATION_FIELD] == bill
        assert {p.name for p in directory.iterdir()} == (
            {"card.json"} if point == "second_proof" else {"card.json", "entry.json", "run.json"})
        with pytest.raises(ValueError, match="consumed"):
            finalization.finalize_verified_seeded_run(repository, tmp_path, "child")
        assert get_record("child") == current
