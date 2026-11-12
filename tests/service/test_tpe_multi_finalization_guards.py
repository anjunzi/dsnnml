"""Real vector-root transactions; delivery proofs and time are simulated here."""

import copy
from types import SimpleNamespace

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_cnn_execution, tpe_completion
from dsnnml.service.node_runner import NodeExecutionResult
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_queue import transition_queued_multi_root
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_queue import pending


def published(tmp_path, monkeypatch):
    repository, root = pending(tmp_path)
    transition_queued_multi_root(repository, tmp_path, "run", start=True)
    report = dict(version="tpe-publication-settlement-v1", phase="published", settlement_performed=False,
                  run_success_authorized=False, charged_seconds=20., remaining_seconds=100., reserved_epochs=2)
    with repository._connect() as connection:
        repository._upsert_run(connection, {
            **repository.get_run("run"), "tpe_publication": {"phase": "published"},
            "tpe_publication_settlement": {**report, "settlement_performed": True}})
    (root / "card.json").write_bytes(_bytes({"evaluation": {"summary": {"r2": .9}}}))
    monkeypatch.setattr(tpe_completion, "inspect_multi_publication_settlement",
                        lambda *a, **k: copy.deepcopy(report))
    monkeypatch.setattr(tpe_completion, "load_published_multi_tpe_delivery",
                        lambda *a, **k: NodeExecutionResult(outputs={"summary": {"r2": .9}}))
    return repository, root, report


def test_finalization_rechecks_under_separate_guards_on_each_side_of_write(tmp_path, monkeypatch):
    from dsnnml.service import tpe_delivery_audit as audit

    repository, _, _ = published(tmp_path, monkeypatch)
    observations, writes = [], []
    acceptance, publish = tpe_completion.evaluate_acceptance, tpe_completion._publish

    def inspect(*args, **kwargs):
        state = audit._CURRENT.get()[2]
        assert state.get("historical_views")
        observations.append(state)
        return acceptance(*args, **kwargs)

    def write(path, value):
        assert audit._CURRENT.get() is None, "proof guard escaped into a completion write"
        writes.append(path.name)
        return publish(path, value)

    monkeypatch.setattr(tpe_completion, "evaluate_acceptance", inspect)
    monkeypatch.setattr(tpe_completion, "_publish", write)
    final, reused = tpe_completion.complete_multi_tpe_run(repository, tmp_path, "run")
    assert final["status"] == "succeeded" and not reused
    assert len(observations) == 2 and observations[0] is not observations[1]
    assert all(not state["open"] for state in observations)
    assert writes == ["card.json", "entry.json", "run.json"]


@pytest.mark.parametrize("point", ["first_proof", "final_proof", "transaction"])
@pytest.mark.parametrize("fault", ["failure", "cancel", "budget"])
def test_vector_finalization_failure_preserves_cost_and_blocks_reentry(tmp_path, monkeypatch, point, fault):
    repository, root, bill = published(tmp_path, monkeypatch)
    original = repository.get_run("run")
    card = (root / "card.json").read_bytes()
    clock, proofs = [0.], []
    monkeypatch.setattr(tpe_cnn_execution, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def fault_now():
        clock[0] = 101. if fault == "budget" else 3.
        if fault == "failure":
            raise OSError("injected finalization failure")
        if fault == "cancel":
            raise CancellationRequested("injected finalization cancellation", "test")

    acceptance = tpe_completion.evaluate_acceptance

    def inspect(*args, **kwargs):
        result = acceptance(*args, **kwargs)
        proofs.append(True)
        if (point == "first_proof" and len(proofs) == 1) or (point == "final_proof" and len(proofs) == 2):
            fault_now()
        return result

    monkeypatch.setattr(tpe_completion, "evaluate_acceptance", inspect)
    upsert = repository._upsert_run

    def commit(connection, run):
        upsert(connection, run)
        if point == "transaction" and run.get("status") == "succeeded":
            fault_now()

    monkeypatch.setattr(repository, "_upsert_run", commit)
    error = {"failure": OSError, "cancel": CancellationRequested, "budget": TimeoutError}[fault]
    with pytest.raises(error):
        tpe_completion.complete_multi_tpe_run(repository, tmp_path, "run")
    current = repository.get_run("run")
    assert current["status"] == "running" and "tpe_completion" not in current
    assert current["tpe_publication_settlement"] == original["tpe_publication_settlement"]
    cost = current["tpe_finalization"]
    assert cost["phase"] == ("canceled" if fault == "cancel" else "failed")
    assert cost["charged_seconds"] == bill["charged_seconds"] + clock[0]
    assert cost["remaining_seconds"] == max(0., bill["remaining_seconds"] - clock[0])
    assert cost["reserved_epochs"] == 2
    assert (root / "card.json").read_bytes() == card
    if point != "first_proof":
        assert cost["partial_files"] and (root / "tpe-completion/card.json").is_file()
    before, count = _files(root), len(proofs)
    with pytest.raises(ValueError, match="consumed|unconfirmed"):
        tpe_completion.complete_multi_tpe_run(repository, tmp_path, "run")
    assert _files(root) == before and len(proofs) == count
    assert repository.get_run("run") == current
    monkeypatch.setattr(tpe_completion, "evaluate_acceptance", acceptance)
    monkeypatch.setattr(repository, "_upsert_run", upsert)
    partial = _files(root / "tpe-completion")
    final, reused = tpe_completion.close_multi_tpe_finalization_failure(
        repository, tmp_path, "run", error="verified finalization fault")
    assert not reused and final["status"] == ("canceled" if fault == "cancel" else "failed")
    assert final["tpe_finalization"] == cost
    assert _files(root / "tpe-completion") == partial
    before = _files(root)
    assert tpe_completion.close_multi_tpe_finalization_failure(
        repository, tmp_path, "run", error="verified finalization fault") == (final, True)
    assert _files(root) == before


def test_vector_final_proof_rechecks_changed_delivery(tmp_path, monkeypatch):
    repository, root, _ = published(tmp_path, monkeypatch)
    acceptance = tpe_completion.evaluate_acceptance

    def change(*args, **kwargs):
        result = acceptance(*args, **kwargs)
        monkeypatch.setattr(tpe_completion, "load_published_multi_tpe_delivery",
                            lambda *a, **k: NodeExecutionResult(outputs={"summary": {"r2": .1}}))
        return result

    monkeypatch.setattr(tpe_completion, "evaluate_acceptance", change)
    before = _files(root)
    with pytest.raises(ValueError, match="delivery or model card changed"):
        tpe_completion.inspect_multi_tpe_completion(repository, tmp_path, "run")
    assert _files(root) == before and repository.get_run("run")["status"] == "running"


def test_descendant_finalization_failure_closes_without_refunding_budget(tmp_path, monkeypatch):
    """Real lineage/closure transactions, with explicitly simulated delivery proof."""
    from tests.service.test_tpe_multi_retry_registration import _status
    from tests.service.test_tpe_retry_registration import child

    repository, root, bill = published(tmp_path, monkeypatch)
    source = _status(repository, root, repository.get_run("run"), "failed")
    target = child(source, "finalization-failure")
    repository.reserve_retry(source=source, initial_run=target)
    target_root = tmp_path / target["job_id"]
    _status(repository, target_root, {
        **target, "tpe_publication": {"phase": "published"},
        "tpe_publication_settlement": {**bill, "settlement_performed": True},
    }, "running")
    (target_root / "card.json").write_bytes((root / "card.json").read_bytes())
    ancestor_files = _files(root)
    ancestor = repository.get_run_with_order("run")
    clock = [0.]
    monkeypatch.setattr(tpe_cnn_execution, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    acceptance = tpe_completion.evaluate_acceptance

    def fail(*args, **kwargs):
        clock[0] = 3.
        raise OSError("descendant finalization failure")

    monkeypatch.setattr(tpe_completion, "evaluate_acceptance", fail)
    with pytest.raises(OSError, match="descendant finalization failure"):
        tpe_completion.complete_multi_tpe_run(repository, tmp_path, target["job_id"])
    cost = repository.get_run(target["job_id"])["tpe_finalization"]
    assert cost["charged_seconds"] == 23. and cost["remaining_seconds"] == 97.
    assert cost["reserved_epochs"] == 2
    monkeypatch.setattr(tpe_completion, "evaluate_acceptance", acceptance)
    publication_reader = tpe_completion.inspect_multi_publication_settlement

    def inspect_publication(repo, request, order, **kwargs):
        # The real recovery publication reader reaches preparation lifecycle
        # validation after closure; preserve that seam in this small fixture.
        from dsnnml.service.tpe_delivery_preparation_supervision import _frozen_closed_status

        record = repo.get_run_with_order(target["job_id"])
        if record["run"]["status"] in {"failed", "canceled"}:
            _frozen_closed_status(repo, target_root, record, _multi=True)
        return publication_reader(repo, request, order, **kwargs)

    monkeypatch.setattr(tpe_completion, "inspect_multi_publication_settlement", inspect_publication)
    final, reused = tpe_completion.close_multi_tpe_finalization_failure(
        repository, tmp_path, target["job_id"], error="verified descendant finalization fault")
    assert not reused and final["status"] == "failed"
    assert final["tpe_finalization"] == cost and "tpe_completion" not in final
    before = _files(target_root)
    assert tpe_completion.close_multi_tpe_finalization_failure(
        repository, tmp_path, target["job_id"], error="verified descendant finalization fault") == (final, True)
    assert _files(target_root) == before
    assert _files(root) == ancestor_files and repository.get_run_with_order("run") == ancestor
    # The history view must not conceal changed terminal metadata on disk.
    from dsnnml.service.tpe_attempt_evidence import _decode

    status_path = target_root / "status.json"
    raw = status_path.read_bytes()
    try:
        status_path.write_bytes(_bytes({**_decode(raw), "error": "tampered terminal metadata"}))
        with pytest.raises(ValueError):
            tpe_completion.close_multi_tpe_finalization_failure(
                repository, tmp_path, target["job_id"], error="verified descendant finalization fault")
    finally:
        status_path.write_bytes(raw)
    assert _files(target_root) == before and repository.get_run(target["job_id"]) == final
