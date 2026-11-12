"""Minimal actual seeded retry training, no public dispatch/export acceptance."""

import os

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_authority import SEED_RETRY_FIELD
from dsnnml.service.tpe_seed_preparation import prepare_seeded_retry
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from dsnnml.service.tpe_seed_retry_execution import execute_seeded_retry
from dsnnml.service.tpe_seed_retry_plan import open_seeded_search, seeded_candidate_context
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_cnn_resume import _Interrupt
from tests.service.test_tpe_nd_retry_api import _assert_checkpoint_state_equal
from tests.service.test_tpe_seed_authority import owned
from tests.service.test_tpe_seed_retry_plan import _partial_seed_worker


def continuous(tmp_path, order):
    root = tmp_path / "continuous"
    root.mkdir()
    (root / "tpe").mkdir()
    compiled = prepare_seeded_tpe_order(order, root, "continuous")
    search = open_seeded_search(compiled)
    search.initialize()
    def context(journal, seed):
        return seeded_candidate_context(compiled, journal, seed)
    while True:
        snapshot = search.read()
        if snapshot["decision"]["status"] == "complete":
            return root, snapshot
        if snapshot["decision"]["status"] == "append_event":
            search.advance(snapshot["state"]["revision"], context)
            continue
        journal = search.candidate(context)
        for seed in compiled["repetitions"]["training_seeds"]:
            event = journal.contract["history"][-1]
            (journal._storage.directory.parent / f"seed-{seed:010d}" / f"trial-{event['number'] + 1:03d}").mkdir(parents=True)
            revision = journal.read()["state"]["revision"]
            journal.advance(revision, lambda s: context(journal, s))
            execute_cnn_field(context(journal, seed), _selection_only=True)
            journal.advance(revision + 1, lambda s: context(journal, s), complete=True)
        search.advance(snapshot["state"]["revision"], context)


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU source")
@pytest.mark.parametrize("mode", ["success", "budget", "cancel"])
def test_single_use_actual_training_and_replay_budget(tmp_path, monkeypatch, mode):
    repository = owned(tmp_path, real=True, worker=_partial_seed_worker,
                       max_reserved_epochs=8 if mode == "budget" else 12)
    reserve_seeded_retry(repository, tmp_path, "run", "child")
    prepare_seeded_retry(repository, tmp_path, "run", "child")
    before, source = _files(tmp_path / "run"), repository.get_run_with_order("run")
    calls = []
    step = torch.optim.Adam.step
    def counted(self, *args, **kwargs):
        calls.append(1)
        return step(self, *args, **kwargs)
    monkeypatch.setattr(torch.optim.Adam, "step", counted)
    monkeypatch.setattr(torch.onnx, "export", lambda *a, **k: pytest.fail("retry trials exported"))
    if mode == "success":
        result = execute_seeded_retry(repository, tmp_path, "run", "child")
        assert result["phase"] == "trials_completed" and len(calls) == 21
        assert result["reserved_epochs"] == 9  # Original 8 planned epochs + one replay.
        assert len(result["journal"]["state"]["completed"]) == 2
        assert not result["delivery_performed"] and repository.get_run("child")["status"] == "running"
        baseline, snapshot = continuous(tmp_path, source["order"])
        assert snapshot["state"]["history"] == result["journal"]["state"]["history"]
        _assert_checkpoint_state_equal(baseline, tmp_path / "child", 4,
            pattern="tpe/candidate-*/seed-*/trial-*/checkpoints/in_progress/*resume.json")
    elif mode == "budget":
        with pytest.raises(TimeoutError, match="epoch budget"):
            execute_seeded_retry(repository, tmp_path, "run", "child")
        result = repository.get_run("child")[SEED_RETRY_FIELD]
        assert result["phase"] == "execution_failed" and result["reserved_epochs"] == 7 and len(calls) == 15
    else:
        with pytest.raises(CancellationRequested):
            execute_seeded_retry(repository, tmp_path, "run", "child",
                cancellation_token=_Interrupt("seeded_retry_before_training", 1))
        result = repository.get_run("child")[SEED_RETRY_FIELD]
        assert result["phase"] == "execution_canceled" and result["reserved_epochs"] == 3 and not calls
    assert _files(tmp_path / "run") == before and repository.get_run_with_order("run") == source
    with pytest.raises(OrderConflictError):
        execute_seeded_retry(repository, tmp_path, "run", "child")
    assert repository.get_run("child")[SEED_RETRY_FIELD] == result
