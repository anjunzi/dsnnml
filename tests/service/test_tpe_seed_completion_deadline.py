"""Entry clock controls; owned verification and finalization are stubbed."""

import pytest

from dsnnml.service import tpe_seed_completion as completion
from dsnnml.service import tpe_seed_completion_verification as verification
from dsnnml.service import tpe_seed_finalization as finalization
from dsnnml.service.tpe_cnn_execution import _Deadline
from dsnnml.service.tpe_seed_settlement import PUBLICATION_SETTLEMENT_FIELD
from tests.service.test_tpe_seed_authority import owned


@pytest.mark.parametrize("point", ["repository_read", "verification", "finalization"])
def test_one_clock_covers_lookup_both_proofs_and_commit(tmp_path, monkeypatch, point):
    repository = owned(tmp_path)  # Format/lineage fixture only; no real training.
    before = repository.get_run_with_order("child")
    before["run"][PUBLICATION_SETTLEMENT_FIELD] = {"remaining_seconds": 5.}
    with repository._connect() as connection:
        repository._upsert_run(connection, before["run"])
    clock, created, tokens = [0.], [], []
    class TestDeadline(_Deadline):
        def __init__(self, seconds, token):
            super().__init__(seconds, token)
            self.origin = clock[0]
            created.append(self)

        def elapsed(self):
            return clock[0] - self.origin
    monkeypatch.setattr(completion, "_Deadline", TestDeadline)
    def verify(*args, cancellation_token=None, **kwargs):
        tokens.append(cancellation_token)
        clock[0] += 6 if point == "verification" else 3
        cancellation_token.raise_if_requested("test_verification")
    def finalize(*args, cancellation_token=None, **kwargs):
        tokens.append(cancellation_token)
        clock[0] += 3
        cancellation_token.raise_if_requested("test_finalization")
        raise AssertionError("finalization obtained a fresh budget")
    monkeypatch.setattr(verification, "execute_owned_seeded_completion_verification", verify)
    monkeypatch.setattr(finalization, "finalize_verified_seeded_run", finalize)
    get_record = repository.get_run_with_order
    if point == "repository_read":
        def slow_read(run_id):
            result = get_record(run_id)
            clock[0] = 6.
            return result
        monkeypatch.setattr(repository, "get_run_with_order", slow_read)
    with pytest.raises(TimeoutError, match="cooperative time budget exhausted"):
        completion.complete_seeded_run(repository, tmp_path, "child")
    assert len(created) == 1 and created[0].origin == 0 and created[0].seconds == 5
    assert all(token is created[0] for token in tokens)
    assert len(tokens) == {"repository_read": 0, "verification": 1, "finalization": 2}[point]
    assert get_record("child") == before
    assert not (tmp_path / "child/seeded-tpe-completion").exists()


@pytest.mark.parametrize("remaining", [None, True, 0, -1, float("nan"), float("inf"), 3601])
def test_invalid_remainder_rejects_before_any_proof(tmp_path, monkeypatch, remaining):
    repository = owned(tmp_path)
    run = repository.get_run("child")
    with repository._connect() as connection:
        repository._upsert_run(connection, {**run, PUBLICATION_SETTLEMENT_FIELD: {"remaining_seconds": remaining}})
    def forbidden(*args, **kwargs):
        raise AssertionError("invalid budget reached numerical proof")
    monkeypatch.setattr(verification, "execute_owned_seeded_completion_verification", forbidden)
    monkeypatch.setattr(finalization, "finalize_verified_seeded_run", forbidden)
    with pytest.raises(ValueError, match="finite positive"):
        completion.complete_seeded_run(repository, tmp_path, "child")
    assert not (tmp_path / "child/seeded-tpe-completion").exists()
