"""Real failure close transactions and restartable replica, mocked numerics."""

import json

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_failure_completion as completion
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_failure import fixture


@pytest.mark.parametrize("point", [None, "tpe_failure_before_commit", "tpe_failure_before_status_replace"])
def test_long_failure_intent_preserves_transaction_and_replay(tmp_path, monkeypatch, point):
    """Exercise the real close/CAS/filesystem boundary, without numerical work."""
    from dsnnml._paths import io_path

    repo, root, _, _ = fixture(tmp_path, monkeypatch)
    name = "intent-" + "x" * (270 - len(str(root)) - 8)
    directory = root / name
    assert len(str(directory)) >= 269
    source = repo.get_run_with_order("run")
    evidence = completion.inspect_training_retry_failure(repo, tmp_path, root.name)

    def closed(repository, jobs_root, run_id, **kwargs):
        # Numerical proof is mocked by this file's fixture; retain real authority.
        authorities = completion.capture_delivery_authorities(repository, repository.get_run_with_order(run_id))
        return {**evidence, "authority_sha256": completion._digest(authorities)}

    class Cancel(CancellationToken):
        def raise_if_requested(self, phase=None):
            if point and phase == point:
                raise CancellationRequested("owned close cancellation", phase)
            return super().raise_if_requested(phase)

    def close(token=None):
        return completion._close_failure(repo, tmp_path, root.name, error="owned failure",
            cancellation_token=token, directory_name=name,
            inspect_running=completion.inspect_training_retry_failure, inspect_closed=closed)

    if point:
        with pytest.raises(CancellationRequested):
            close(Cancel())
        assert repo.get_run(root.name)["status"] == ("running" if point.endswith("before_commit") else "failed")
        assert json.loads((root / "status.json").read_text())["status"] == "running"
    final, reused = close()
    assert final["status"] == "failed" and reused == bool(point)
    assert json.loads(io_path(directory / "run.json").read_text()) == final
    files = _files(root)
    assert close() == (final, True)
    assert _files(root) == files and repo.get_run_with_order("run") == source
    io_path(directory / "entry.json").write_text("{}")
    files = _files(root)
    with pytest.raises(ValueError):
        close()
    assert _files(root) == files and repo.get_run(root.name) == final


@pytest.mark.parametrize("point", [None, "tpe_failure_before_commit", "tpe_failure_before_status_replace"])
def test_failure_close_and_interrupted_replica_resume(tmp_path, monkeypatch, point):
    repo, root, _, _ = fixture(tmp_path, monkeypatch)
    source = repo.get_run("run")

    class Cancel(CancellationToken):
        def raise_if_requested(self, phase=None):
            if point and point == phase:
                raise CancellationRequested("owned close cancellation", phase)
            return super().raise_if_requested(phase)

    if point:
        with pytest.raises(CancellationRequested):
            completion.close_training_retry_failure(repo, tmp_path, root.name, error="owned training failure", cancellation_token=Cancel())
        assert repo.get_run(root.name)["status"] == ("running" if point.endswith("before_commit") else "failed")
        assert json.loads((root / "status.json").read_text())["status"] == "running"
    final, reused = completion.close_training_retry_failure(repo, tmp_path, root.name, error="owned training failure")
    assert reused == bool(point) and final["status"] == "failed"
    assert json.loads((root / "status.json").read_text()) == final
    before = _files(root)
    assert completion.close_training_retry_failure(repo, tmp_path, root.name, error="owned training failure") == (final, True)
    assert _files(root) == before and repo.get_run("run") == source


@pytest.mark.parametrize("fault", ["ancestor", "replica", "intent", "different_error"])
def test_close_replay_rejects_external_changes(tmp_path, monkeypatch, fault):
    repo, root, _, _ = fixture(tmp_path, monkeypatch)
    completion.close_training_retry_failure(repo, tmp_path, root.name, error="owned training failure")
    if fault == "ancestor":
        repo.upsert_run({**repo.get_run("run"), "changed": True})
    elif fault == "replica":
        (root / "status.json").write_text("{}")
    elif fault == "intent":
        (root / "tpe-failure-completion/entry.json").write_text("{}")
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        completion.close_training_retry_failure(repo, tmp_path, root.name,
            error="different" if fault == "different_error" else "owned training failure")
    assert repo.get_run(root.name) == before and _files(root) == files


def test_canceled_training_is_not_closed_as_failure(tmp_path, monkeypatch):
    repo, root, _, _ = fixture(tmp_path, monkeypatch, phase="canceled")
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError, match="canceled lifecycle"):
        completion.close_training_retry_failure(repo, tmp_path, root.name, error="not an ordinary failure")
    assert repo.get_run(root.name) == before and _files(root) == files


def test_completion_intent_changed_during_final_proof_is_rejected(tmp_path, monkeypatch):
    repo, root, _, _ = fixture(tmp_path, monkeypatch)
    original = completion.inspect_closed_training_retry_failure

    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        (root / "tpe-failure-completion/entry.json").write_text("{}")
        return result

    monkeypatch.setattr(completion, "inspect_closed_training_retry_failure", changed)
    with pytest.raises(ValueError, match="files changed"):
        completion.close_training_retry_failure(repo, tmp_path, root.name, error="owned failure")
    assert repo.get_run(root.name)["status"] == "failed"


@pytest.mark.parametrize("stop_file", ["entry.json", "run.json"])
@pytest.mark.parametrize("changed", [None, "ancestor", "bill", "unknown_file"])
def test_partial_close_intent_is_reproved_not_blindly_completed(tmp_path, monkeypatch, stop_file, changed):
    repo, root, field, _ = fixture(tmp_path, monkeypatch)
    original = completion._publish

    def interrupted(path, value):
        if path.name == stop_file:
            raise OSError("owned partial intent write")
        return original(path, value)

    monkeypatch.setattr(completion, "_publish", interrupted)
    with pytest.raises(OSError, match="partial intent"):
        completion.close_training_retry_failure(repo, tmp_path, root.name, error="owned failure")
    monkeypatch.setattr(completion, "_publish", original)
    assert repo.get_run(root.name)["status"] == "running"
    directory = root / "tpe-failure-completion"
    if changed == "ancestor":
        repo.upsert_run({**repo.get_run("run"), "changed": True})
    elif changed == "bill":
        run = repo.get_run(root.name)
        run[field]["charged_seconds"] += 1
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
    elif changed == "unknown_file":
        (directory / "unexpected.json").write_text("{}")
    # An empty directory contains no frozen previous ancestry. A fresh proof of
    # the current ancestry is legitimate; the numerical mock does not reject it.
    rejected = changed == "bill" or (stop_file == "run.json" and changed == "ancestor") or (
        stop_file == "entry.json" and changed == "unknown_file")
    before, files = repo.get_run(root.name), _files(root)
    if rejected:
        with pytest.raises(ValueError):
            completion.close_training_retry_failure(repo, tmp_path, root.name, error="owned failure")
        assert repo.get_run(root.name) == before and _files(root) == files
    else:
        final, reused = completion.close_training_retry_failure(repo, tmp_path, root.name, error="owned failure")
        assert reused and final["status"] == "failed"
        assert json.loads((root / "status.json").read_text()) == final
