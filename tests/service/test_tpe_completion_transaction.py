"""Real completion transactions and files; delivery numerics are simulated."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_completion as completion
from dsnnml.service.node_runner import NodeExecutionResult
from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from tests.service.test_tpe_completion import published
from tests.service.test_tpe_retry_registration import child as retry_child


def files(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_success_commit_is_idempotent_and_preserves_published_card(tmp_path, monkeypatch):
    repo, order, root, _ = published(tmp_path, monkeypatch)
    raw = (root / "card.json").read_bytes()
    final, reused = completion.complete_tpe_run(repo, tmp_path, root.name)
    assert not reused and final["status"] == "succeeded"
    assert final["tpe_completion"]["before_run"]["status"] == "running"
    assert (root / "card.json").read_bytes() == raw
    assert json.loads((root / "tpe-completion/card.json").read_text())["acceptance"] == final["acceptance"]
    before = files(root)
    assert completion.complete_tpe_run(repo, tmp_path, root.name) == (final, True)
    assert completion.load_completed_tpe_run(repo, tmp_path, root.name)["run"] == final
    assert files(root) == before


def test_status_writers_cannot_forge_or_erase_completion(tmp_path, monkeypatch):
    repo, order, root, _ = published(tmp_path, monkeypatch)
    old = repo.get_run(root.name)
    repo.upsert_run({**old, "tpe_completion": {"forged": True}})
    assert "tpe_completion" not in repo.get_run(root.name)
    with pytest.raises(OrderConflictError):
        repo.upsert_run({**old, "status": "succeeded"})
    final, _ = completion.complete_tpe_run(repo, tmp_path, root.name)
    with pytest.raises(OrderConflictError):
        repo.upsert_run(old)
    assert repo.get_run(root.name) == final


@pytest.mark.parametrize("safe_point", ["tpe_frozen_lifecycle", "tpe_completion_binding", "tpe_delivery_lineage",
                                       "tpe_delivery_lineage_recheck"])
def test_frozen_completed_lifecycle_preserves_cancellation(tmp_path, monkeypatch, safe_point):
    from dsnnml.service.tpe_delivery_preparation_supervision import _frozen_closed_status

    repo, _, root, _ = published(tmp_path, monkeypatch)
    final, _ = completion.complete_tpe_run(repo, tmp_path, root.name)
    before = files(root)

    class CancelAt:
        def raise_if_requested(self, point):
            if point == safe_point:
                raise CancellationRequested("cancel completed lifecycle inspection", point)

    with pytest.raises(CancellationRequested):
        _frozen_closed_status(repo, root, repo.get_run_with_order(root.name), CancelAt())
    assert repo.get_run(root.name) == final and files(root) == before


@pytest.mark.parametrize("target", ["card.json", "entry.json", "run.json", "published_card", "ancestor", "summary"])
def test_completed_load_rejects_changed_files_and_authority(tmp_path, monkeypatch, target):
    repo, order, root, _ = published(tmp_path, monkeypatch)
    completion.complete_tpe_run(repo, tmp_path, root.name)
    if target == "ancestor":
        repo.upsert_run({**repo.get_run("run"), "changed": True})
    elif target == "summary":
        run = repo.get_run(root.name)
        run["summary"]["r2"] = .1
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
    else:
        path = root / "card.json" if target == "published_card" else root / "tpe-completion" / target
        path.write_text("{}")
    with pytest.raises(ValueError):
        completion.load_completed_tpe_run(repo, tmp_path, root.name)


@pytest.mark.parametrize("fault", ["cancel", "rollback", "ancestor"])
def test_unconfirmed_completion_never_becomes_success_or_replays(tmp_path, monkeypatch, fault):
    repo, order, root, _ = published(tmp_path, monkeypatch)
    token = CancellationToken()
    if fault == "rollback":
        original = repo._upsert_run
        def fail(connection, value):
            original(connection, value)
            if value.get("status") == "succeeded":
                raise RuntimeError("injected commit failure")
        monkeypatch.setattr(repo, "_upsert_run", fail)
    else:
        original = completion._publish
        def change(path, value):
            original(path, value)
            if path.name == "run.json":
                if fault == "cancel":
                    token.request("cancel before commit")
                else:
                    repo.upsert_run({**repo.get_run("run"), "changed": True})
        monkeypatch.setattr(completion, "_publish", change)
    with pytest.raises((ValueError, RuntimeError, CancellationRequested)):
        completion.complete_tpe_run(repo, tmp_path, root.name, cancellation_token=token)
    assert repo.get_run(root.name)["status"] == "running"
    assert "tpe_completion" not in repo.get_run(root.name)
    before = files(root)
    with pytest.raises(ValueError, match="unconfirmed"):
        completion.complete_tpe_run(repo, tmp_path, root.name)
    assert files(root) == before


def _completion_exit_child(directory, fault):
    """Only this test-owned process exits; numerics are explicitly simulated."""
    with pytest.MonkeyPatch.context() as patch:
        repo, _, root, _ = published(Path(directory), patch)
        if fault == "claimed":
            def exit_before_proof(*args, **kwargs):
                os._exit(94)
            patch.setattr(completion, "inspect_tpe_completion", exit_before_proof)
        elif fault == "files":
            original = completion._publish

            def exit_after_file(path, value):
                original(path, value)
                os._exit(91)

            patch.setattr(completion, "_publish", exit_after_file)
        elif fault == "transaction":
            original = repo._upsert_run

            def exit_before_commit(connection, value):
                original(connection, value)
                if value.get("status") == "succeeded":
                    os._exit(92)

            patch.setattr(repo, "_upsert_run", exit_before_commit)
        completion.complete_tpe_run(repo, Path(directory), root.name)
        os._exit(93)


@pytest.mark.parametrize("fault,exitcode", [("claimed", 94), ("files", 91), ("transaction", 92), ("committed", 93)])
def test_owner_process_exit_keeps_committed_and_unconfirmed_states_distinct(tmp_path, monkeypatch, fault, exitcode):
    child = subprocess.run(
        [sys.executable, "-B", "-c",
         "import sys; from tests.service.test_tpe_completion_transaction import _completion_exit_child; "
         "_completion_exit_child(sys.argv[1], sys.argv[2])", str(tmp_path), fault],
        cwd=str(Path(__file__).resolve().parents[2]), capture_output=True, timeout=30,
    )
    assert child.returncode == exitcode, child.stderr.decode("utf-8", errors="replace")
    repo = ProductionOrderRepository(tmp_path)
    root = tmp_path / retry_child(repo.get_run_with_order("run"), "prepare-observation")["job_id"]
    run = repo.get_run(root.name)
    before = files(root)
    if fault != "committed":
        assert run["status"] == "running" and "tpe_completion" not in run
        if fault == "claimed":
            assert run["tpe_finalization"]["phase"] == "finalizing"
            assert not (root / "tpe-completion").exists()
            with pytest.raises(ValueError, match="settled stopped"):
                completion.close_tpe_finalization_failure(repo, tmp_path, root.name, error="hard exit")
        with pytest.raises(ValueError, match="unconfirmed"):
            completion.complete_tpe_run(repo, tmp_path, root.name)
        with pytest.raises(ValueError, match="protected completion"):
            completion.load_completed_tpe_run(repo, tmp_path, root.name)
    else:
        assert run["status"] == "succeeded"
        report = {**run["tpe_publication_settlement"], "settlement_performed": False}
        monkeypatch.setattr(completion, "inspect_publication_settlement", lambda *a, **k: copy.deepcopy(report))
        result = NodeExecutionResult(outputs={"summary": {"r2": .9}})
        monkeypatch.setattr(completion, "load_published_tpe_delivery", lambda *a, **k: copy.deepcopy(result))
        assert completion.load_completed_tpe_run(repo, tmp_path, root.name)["run"] == run
        assert completion.complete_tpe_run(repo, tmp_path, root.name) == (run, True)
    assert files(root) == before
