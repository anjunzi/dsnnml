"""Finalization failure is not publication failure; no numerical training here."""

from types import SimpleNamespace

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_cnn_execution, tpe_completion, tpe_lifecycle
from dsnnml.service.tpe_journal import _bytes
from tests.service.test_tpe_completion import published
from tests.service.test_tpe_completion_transaction import files


def test_closed_proof_reader_matches_terminal_replica(tmp_path, monkeypatch):
    import json

    repository, order, root, _ = published(tmp_path, monkeypatch)
    (root / "order.json").write_bytes(_bytes(order))
    (root / "status.json").write_bytes(_bytes(repository.get_run(root.name)))
    proof = tpe_completion.inspect_publication_settlement

    def replica_bound(reader, *args, **kwargs):
        assert reader.get_run_with_order(root.name)["run"]["status"] == json.loads(
            (root / "status.json").read_bytes()
        )["status"], "historical reader contradicts actual lifecycle replica"
        return proof(reader, *args, **kwargs)

    monkeypatch.setattr(tpe_completion, "inspect_publication_settlement", replica_bound)
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise TimeoutError("final acceptance failed")
        patch.setattr(tpe_completion, "evaluate_acceptance", fail)
        with pytest.raises(TimeoutError):
            tpe_completion.complete_tpe_run(repository, tmp_path, root.name)
    assert tpe_completion.close_tpe_finalization_failure(
        repository, tmp_path, root.name, error="close stopped finalization"
    )[0]["status"] == "failed"


@pytest.mark.parametrize("mode", ["timeout", "cancel"])
def test_owner_closes_finalization_without_rewriting_publication(tmp_path, monkeypatch, mode):
    repository, order, root, bill = published(tmp_path, monkeypatch)
    original = repository.get_run(root.name)
    (root / "order.json").write_bytes(_bytes(order))
    (root / "status.json").write_bytes(_bytes(original))
    parent = repository.get_run("run")
    clock, token = [0.], CancellationToken()
    monkeypatch.setattr(tpe_cnn_execution, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    acceptance = tpe_completion.evaluate_acceptance

    def fail(*args, **kwargs):
        result = acceptance(*args, **kwargs)
        if mode == "timeout":
            clock[0] = bill["remaining_seconds"] + 1.
        else:
            clock[0] = 2.
            token.request("cancel finalization")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(tpe_completion, "evaluate_acceptance", fail)
        with pytest.raises(TimeoutError if mode == "timeout" else CancellationRequested) as failure:
            tpe_completion.complete_tpe_run(repository, tmp_path, root.name, cancellation_token=token)
    consumed = repository.get_run(root.name)["tpe_finalization"]
    if tpe_lifecycle.sys.platform.startswith("linux"):
        # This direct-completion fixture never armed a Linux stage. Its worker
        # accounting cannot replace an original supervisor's stopped receipt.
        before, snapshot = repository.get_run_with_order(root.name), files(root)
        with pytest.raises((ValueError, OSError)):
            tpe_lifecycle._close_stopped(repository, tmp_path, root.name, failure.value, mode == "cancel")
        assert repository.get_run_with_order(root.name) == before and files(root) == snapshot
        assert repository.get_run("run") == parent
        return
    final = tpe_lifecycle._close_stopped(repository, tmp_path, root.name, failure.value, mode == "cancel")
    assert final["status"] == ("failed" if mode == "timeout" else "canceled")
    assert final["tpe_finalization"] == consumed
    assert final["tpe_publication_settlement"] == original["tpe_publication_settlement"]
    assert final["tpe_publication"] == original["tpe_publication"]
    assert repository.get_run("run") == parent
    snapshot = files(root)
    assert tpe_lifecycle._close_stopped(repository, tmp_path, root.name, failure.value, mode == "cancel") == final
    assert files(root) == snapshot
    with pytest.raises(ValueError, match="consumed|unconfirmed"):
        tpe_completion.complete_tpe_run(repository, tmp_path, root.name)


@pytest.mark.parametrize("fault", ["charged", "remaining", "epochs", "phase", "error_type", "before_run", "partial"])
def test_changed_finalization_accounting_cannot_authorize_close(tmp_path, monkeypatch, fault):
    repository, order, root, _ = published(tmp_path, monkeypatch)
    original = repository.get_run(root.name)
    (root / "order.json").write_bytes(_bytes(order))
    (root / "status.json").write_bytes(_bytes(original))

    def fail(*args, **kwargs):
        raise RuntimeError("injected acceptance failure")

    with monkeypatch.context() as patch:
        patch.setattr(tpe_completion, "evaluate_acceptance", fail)
        with pytest.raises(RuntimeError, match="injected acceptance"):
            tpe_completion.complete_tpe_run(repository, tmp_path, root.name)
    changed = repository.get_run(root.name)
    cost = changed["tpe_finalization"]
    if fault in {"charged", "remaining", "epochs"}:
        cost[{"charged": "charged_seconds", "remaining": "remaining_seconds", "epochs": "reserved_epochs"}[fault]] += 1
    elif fault == "phase":
        cost["phase"] = "finalizing"
    elif fault == "error_type":
        cost["error_type"] = "CancellationRequested"
    elif fault == "before_run":
        cost["before_run"]["status"] = "failed"
    else:
        cost["files_may_exist"] = True
    with repository._connect() as connection:
        repository._upsert_run(connection, changed)
    snapshot = files(root)
    with pytest.raises(ValueError):
        tpe_completion.close_tpe_finalization_failure(repository, tmp_path, root.name, error="cannot close")
    assert repository.get_run(root.name) == changed and files(root) == snapshot


def test_failed_claim_transaction_cannot_run_proof_or_leave_a_consumed_claim(tmp_path, monkeypatch):
    repository, _, root, _ = published(tmp_path, monkeypatch)
    original = repository.get_run(root.name)
    upsert = repository._upsert_run
    proof_calls = []

    def fail_claim(connection, value):
        upsert(connection, value)
        if value.get("tpe_finalization", {}).get("phase") == "finalizing":
            raise RuntimeError("claim transaction rollback")

    def forbidden(*args, **kwargs):
        proof_calls.append(True)
        raise AssertionError("uncommitted claim reached proof")

    with monkeypatch.context() as patch:
        patch.setattr(repository, "_upsert_run", fail_claim)
        patch.setattr(tpe_completion, "inspect_tpe_completion", forbidden)
        with pytest.raises(RuntimeError, match="claim transaction rollback"):
            tpe_completion.complete_tpe_run(repository, tmp_path, root.name)
    assert not proof_calls
    assert repository.get_run(root.name) == original and not (root / "tpe-completion").exists()
    assert tpe_completion.complete_tpe_run(repository, tmp_path, root.name)[0]["status"] == "succeeded"


@pytest.mark.parametrize("fault", ["unchanged", "changed", "missing", "extra"])
def test_partial_finalization_bytes_are_preserved_and_revalidated(tmp_path, monkeypatch, fault):
    repository, order, root, _ = published(tmp_path, monkeypatch)
    (root / "order.json").write_bytes(_bytes(order))
    (root / "status.json").write_bytes(_bytes(repository.get_run(root.name)))
    acceptance, calls = tpe_completion.evaluate_acceptance, []

    def fail_second_proof(*args, **kwargs):
        result = acceptance(*args, **kwargs)
        calls.append(True)
        if len(calls) == 2:
            raise RuntimeError("second proof failed after partial card")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(tpe_completion, "evaluate_acceptance", fail_second_proof)
        with pytest.raises(RuntimeError, match="second proof"):
            tpe_completion.complete_tpe_run(repository, tmp_path, root.name)
    directory = root / "tpe-completion"
    assert set(files(directory)) == {"card.json"}
    if fault == "changed":
        (directory / "card.json").write_bytes(b"{}")
    elif fault == "missing":
        (directory / "card.json").unlink()
    elif fault == "extra":
        (directory / "unbound.json").write_bytes(b"{}")
    snapshot, before = files(root), repository.get_run(root.name)
    partial_snapshot = files(directory)
    if fault == "unchanged":
        final, _ = tpe_completion.close_tpe_finalization_failure(
            repository, tmp_path, root.name, error="second proof failed")
        assert final["status"] == "failed"
        assert files(directory) == partial_snapshot
    else:
        with pytest.raises(ValueError, match="partial finalization"):
            tpe_completion.close_tpe_finalization_failure(
                repository, tmp_path, root.name, error="second proof failed")
        assert repository.get_run(root.name) == before and files(root) == snapshot


@pytest.mark.parametrize("fault", ["commit", "replica", "changed_replica"])
def test_finalization_close_faults_preserve_budget_and_replay_only_owned_replica(tmp_path, monkeypatch, fault):
    from dsnnml._paths import plain_path
    from dsnnml.service import tpe_failure_completion as closing

    repository, order, root, _ = published(tmp_path, monkeypatch)
    (root / "order.json").write_bytes(_bytes(order))
    (root / "status.json").write_bytes(_bytes(repository.get_run(root.name)))

    def fail_proof(*args, **kwargs):
        raise RuntimeError("proof failed")

    with monkeypatch.context() as patch:
        patch.setattr(tpe_completion, "evaluate_acceptance", fail_proof)
        with pytest.raises(RuntimeError, match="proof failed"):
            tpe_completion.complete_tpe_run(repository, tmp_path, root.name)
    before = repository.get_run(root.name)
    status_before = (root / "status.json").read_bytes()
    upsert, replace = repository._upsert_run, closing.os.replace

    def fail_commit(connection, value):
        upsert(connection, value)
        if value.get("status") == "failed":
            raise OSError("injected close commit failure")

    def fail_replica(source, destination):
        if plain_path(destination) == plain_path(root / "status.json"):
            raise OSError("injected status replica failure")
        return replace(source, destination)

    with monkeypatch.context() as patch:
        if fault == "commit":
            patch.setattr(repository, "_upsert_run", fail_commit)
        else:
            patch.setattr(closing.os, "replace", fail_replica)
        with pytest.raises(OSError, match="injected"):
            tpe_completion.close_tpe_finalization_failure(repository, tmp_path, root.name, error="proof failed")
    stopped = repository.get_run(root.name)
    assert stopped["status"] == ("running" if fault == "commit" else "failed")
    assert stopped["tpe_finalization"] == before["tpe_finalization"]
    assert (root / "status.json").read_bytes() == status_before
    if fault == "changed_replica":
        (root / "status.json").write_bytes(status_before + b"\n")
        snapshot = files(root)
        with pytest.raises(ValueError, match="status changed"):
            tpe_completion.close_tpe_finalization_failure(repository, tmp_path, root.name, error="proof failed")
        assert repository.get_run(root.name) == stopped and files(root) == snapshot
        return
    final, reused = tpe_completion.close_tpe_finalization_failure(
        repository, tmp_path, root.name, error="proof failed")
    assert reused and final["status"] == "failed"
    assert final["tpe_finalization"] == before["tpe_finalization"]
    assert (root / "status.json").read_bytes() == _bytes(final)
    snapshot = files(root)
    assert tpe_completion.close_tpe_finalization_failure(
        repository, tmp_path, root.name, error="proof failed") == (final, True)
    assert files(root) == snapshot
