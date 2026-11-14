"""Failure ledger ownership and transactions with real SQLite and receipts."""

from types import SimpleNamespace

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service.tpe_retry_preparation import prepare_tpe_retry_dispatch
from dsnnml.service.tpe_retry_reservation import reserve_tpe_retry
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_preparation_failure import setup


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("mode", ["unclaimed", "interrupted", "failed"])
def test_failure_bill_revalidates_and_is_protected_without_reopening(tmp_path, monkeypatch, stage, mode):
    repo, order, request, root, owner, _ = setup(tmp_path, monkeypatch, stage, mode)
    before, files = repo.get_run(root.name), _files(root)
    function = reserve_tpe_retry if stage == "verification" else prepare_tpe_retry_dispatch
    with pytest.raises(ValueError):
        function(repo, tmp_path, "run", root.name)
    repo.upsert_run({**before, supervision.SETTLEMENT: {"forged": True}})
    assert supervision.SETTLEMENT not in repo.get_run(root.name)
    bill, replay = supervision.settle_retry_preparation_failure(repo, request, order, owner.baseline, stage=stage, mode=mode)
    assert not replay and bill["settlement_performed"] and not bill["recovery_authorized"]
    assert supervision.settle_retry_preparation_failure(repo, request, order, owner.baseline, stage=stage, mode=mode) == (bill, True)
    repo.upsert_run(before)
    assert repo.get_run(root.name) == {**before, supervision.SETTLEMENT: bill} and _files(root) == files
    with pytest.raises(ValueError):
        function(repo, tmp_path, "run", root.name)
    with pytest.raises(ValueError):
        supervision.TPERetryPreparationStopRecorder(repo, request, order, stage=stage)
    (root / f"tpe-retry-{stage}-exit.json").write_text("{}")
    with pytest.raises(ValueError):
        supervision.settle_retry_preparation_failure(repo, request, order, owner.baseline, stage=stage, mode=mode)
    assert repo.get_run(root.name)[supervision.SETTLEMENT] == bill


@pytest.mark.parametrize("target", ["source", "child"])
def test_failure_settlement_checks_authority_after_proof(tmp_path, monkeypatch, target):
    repo, order, request, root, owner, _ = setup(tmp_path, monkeypatch, "preparation", "failed")
    original = supervision.inspect_retry_preparation_failure

    def changed(*args, **kwargs):
        report = original(*args, **kwargs)
        identifier = "run" if target == "source" else root.name
        repo.upsert_run({**repo.get_run(identifier), "changed_after_proof": True})
        return report

    monkeypatch.setattr(supervision, "inspect_retry_preparation_failure", changed)
    with pytest.raises(ValueError):
        supervision.settle_retry_preparation_failure(repo, request, order, owner.baseline, stage="preparation", mode="failed")
    assert supervision.SETTLEMENT not in repo.get_run(root.name)


@pytest.mark.parametrize("replay", [False, True])
def test_failure_bill_cancellation_before_commit_rolls_back(tmp_path, monkeypatch, replay):
    repo, order, request, root, owner, _ = setup(tmp_path, monkeypatch, "preparation", "failed")
    if replay:
        supervision.settle_retry_preparation_failure(repo, request, order, owner.baseline, stage="preparation", mode="failed")
    before, files = repo.get_run(root.name), _files(root)

    class CancelAtCommit(CancellationToken):
        def raise_if_requested(self, point=None):
            if point == "tpe_retry_preparation_before_settlement_commit":
                raise CancellationRequested("cancel after SQL write", point)
            return super().raise_if_requested(point)

    with pytest.raises(CancellationRequested):
        supervision.settle_retry_preparation_failure(repo, request, order, owner.baseline, stage="preparation",
                                                      mode="failed", cancellation_token=CancelAtCommit())
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("replay", [False, True])
def test_original_handoff_recheck_refuses_settlement_and_replay(tmp_path, monkeypatch, replay):
    """The takeover guard runs inside the actual transaction, including replay."""
    repo, order, request, root, owner, _ = setup(tmp_path, monkeypatch, "verification", "unclaimed")
    if replay:
        supervision.settle_retry_preparation_failure(repo, request, order, owner.baseline,
                                                     stage="verification", mode="unclaimed")
    before, files = repo.get_run(root.name), _files(root)

    def refuse_changed_handoff():
        raise ValueError("original handoff changed at transaction boundary")

    with pytest.raises(ValueError, match="original handoff changed"):
        supervision.settle_retry_preparation_failure(repo, request, order, owner.baseline,
            stage="verification", mode="unclaimed", _precommit_check=refuse_changed_handoff)
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("changed", [None, "root", "parent", "child"])
def test_failure_bill_transaction_pins_complete_third_generation(tmp_path, monkeypatch, changed):
    from tests.service.test_tpe_retry_registration import child
    from tests.service.test_tpe_supervision_transaction import setup as transaction_fixture

    repo, parent, _, report = transaction_fixture(tmp_path, monkeypatch)
    repo.upsert_run({**parent, "status": "failed"})
    source = repo.get_run_with_order(parent["job_id"])
    target = child(source, "third-preparation-settlement")
    repo.reserve_retry(source=source, initial_run=target)
    repo.upsert_run({**target, "status": "running"})
    request = SimpleNamespace(runtime=SimpleNamespace(run_id=target["job_id"]))
    ancestors = [repo.get_run("root"), repo.get_run(parent["job_id"])]

    def proof(*args, **kwargs):
        if changed:
            identifier = {"root": "root", "parent": parent["job_id"], "child": target["job_id"]}[changed]
            repo.upsert_run({**repo.get_run(identifier), "changed_after_proof": True})
        return dict(report)

    # Numerical inspection is tested separately; this seam isolates the actual
    # multi-generation SQLite compare-and-set, not a fake repository.
    monkeypatch.setattr(supervision, "inspect_retry_preparation_failure", proof)
    if changed:
        with pytest.raises(ValueError):
            supervision.settle_retry_preparation_failure(repo, request, source["order"], None, stage="verification", mode="failed")
        assert supervision.SETTLEMENT not in repo.get_run(target["job_id"])
    else:
        saved, replay = supervision.settle_retry_preparation_failure(repo, request, source["order"], None, stage="verification", mode="failed")
        assert not replay and repo.get_run(target["job_id"])[supervision.SETTLEMENT] == saved
        assert [repo.get_run("root"), repo.get_run(parent["job_id"])] == ancestors
