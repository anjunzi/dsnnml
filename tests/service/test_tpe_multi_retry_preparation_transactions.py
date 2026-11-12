"""Vector failure bills: real SQLite isolation, not mocked numerical acceptance."""

from types import SimpleNamespace

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_retry_preparation_supervision as supervision
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_retry_preparation_failure import fixture
from tests.service.test_tpe_multi_retry_registration import _source, _status
from tests.service.test_tpe_retry_registration import child


@pytest.mark.parametrize("stage", ["verification", "preparation"])
def test_vector_failure_ledger_is_protected_and_stop_bytes_revalidated(tmp_path, monkeypatch, stage):
    repo, order, request, root, owner = fixture(tmp_path, monkeypatch, stage, "committed_unconfirmed", abnormal=True)
    before = repo.get_run(root.name)
    repo.upsert_run({**before, supervision.SETTLEMENT: {"forged": True}})
    assert repo.get_run(root.name) == before
    bill, reused = supervision.settle_multi_retry_preparation_failure(
        repo, request, order, owner.baseline, stage=stage, mode="committed_unconfirmed")
    assert not reused
    repo.upsert_run(before)
    assert repo.get_run(root.name) == {**before, supervision.SETTLEMENT: bill}
    (root / f"tpe-retry-{stage}-exit.json").write_text("{}")
    with pytest.raises(ValueError):
        supervision.settle_multi_retry_preparation_failure(
            repo, request, order, owner.baseline, stage=stage, mode="committed_unconfirmed")
    assert repo.get_run(root.name)[supervision.SETTLEMENT] == bill


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("replay", [False, True])
def test_vector_failure_cancellation_after_sql_write_rolls_back(tmp_path, monkeypatch, stage, replay):
    repo, order, request, root, owner = fixture(tmp_path, monkeypatch, stage, "failed")
    if replay:
        supervision.settle_multi_retry_preparation_failure(repo, request, order, owner.baseline, stage=stage, mode="failed")
    before, files = repo.get_run(root.name), _files(root)

    class CancelAtCommit(CancellationToken):
        def raise_if_requested(self, point=None):
            if point == "tpe_retry_preparation_before_settlement_commit":
                raise CancellationRequested("cancel after SQL write", point)
            return super().raise_if_requested(point)

    with pytest.raises(CancellationRequested):
        supervision.settle_multi_retry_preparation_failure(
            repo, request, order, owner.baseline, stage=stage, mode="failed", cancellation_token=CancelAtCommit())
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("changed", [None, "root", "parent", "child"])
def test_vector_preparation_settlement_pins_all_three_generations(tmp_path, monkeypatch, changed):
    repo, _, source = _source(tmp_path)
    parent = child(source, "transaction-parent")
    repo.reserve_retry(source=source, initial_run=parent)
    source = _status(repo, tmp_path / parent["job_id"], parent, "failed")
    target = child(source, "transaction-child")
    repo.reserve_retry(source=source, initial_run=target)
    _status(repo, tmp_path / target["job_id"], target, "running")
    request = SimpleNamespace(runtime=SimpleNamespace(run_id=target["job_id"]))
    ancestors = [repo.get_run("run"), repo.get_run(parent["job_id"])]
    report = {"phase": "failed", "charged_seconds": 23., "reserved_epochs": 3,
              "settlement_performed": False, "recovery_authorized": False}

    def proof(*args, **kwargs):
        assert kwargs["_multi"] is True
        if changed:
            key = {"root": "run", "parent": parent["job_id"], "child": target["job_id"]}[changed]
            repo.upsert_run({**repo.get_run(key), "changed_after_proof": True})
        return dict(report)

    # Isolate the actual whole-chain CAS; numerical proof has separate CPU tests.
    monkeypatch.setattr(supervision, "inspect_retry_preparation_failure", proof)
    if changed:
        with pytest.raises(ValueError):
            supervision.settle_multi_retry_preparation_failure(repo, request, source["order"], None, stage="verification", mode="failed")
        assert supervision.SETTLEMENT not in repo.get_run(target["job_id"])
    else:
        saved, reused = supervision.settle_multi_retry_preparation_failure(repo, request, source["order"], None, stage="verification", mode="failed")
        assert not reused and saved == {**report, "settlement_performed": True}
        assert [repo.get_run("run"), repo.get_run(parent["job_id"])] == ancestors
        assert supervision.settle_multi_retry_preparation_failure(repo, request, source["order"], None, stage="verification", mode="failed") == (saved, True)
        report["charged_seconds"] = 0.
        with pytest.raises(ValueError, match="conflicts"):
            supervision.settle_multi_retry_preparation_failure(repo, request, source["order"], None, stage="verification", mode="failed")
        assert repo.get_run(target["job_id"])[supervision.SETTLEMENT] == saved
