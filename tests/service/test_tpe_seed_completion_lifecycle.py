"""Real completion CAS, historical readonly reload and fenced failed commits."""

import os

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_seed_completion as completion
from dsnnml.service import tpe_seed_finalization as finalization
from dsnnml.service.order_repository import AuthorityChangedError, ReadOnlyRunRepository
from dsnnml.service.tpe_seed_publication_dispatch import execute_owned_seeded_publication
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_completion import published_completion


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned CPU completion lifecycle")
@pytest.mark.parametrize("mode", ["success", "cancel", "race"])
def test_complete_and_reload_or_fence_unconfirmed_files(tmp_path, monkeypatch, mode):
    repository = published_completion(tmp_path, monkeypatch)
    _forbid_writes(monkeypatch)
    root = tmp_path / "child"
    files, source_files, rng = _files(root), _files(tmp_path / "run"), torch.get_rng_state().clone()
    reader = ReadOnlyRunRepository(repository.db_path)
    token = CancellationToken()
    original_upsert = repository._upsert_run
    if mode == "cancel":
        def cancel_commit(connection, value):
            original_upsert(connection, value)
            if value.get("status") == "succeeded":
                token.request("cancel success after SQL before commit")
        monkeypatch.setattr(repository, "_upsert_run", cancel_commit)
    if mode == "race":
        inspect = finalization.inspect_seeded_completion_verification
        calls = []
        def mutate_after_validation(*args, **kwargs):
            result = inspect(*args, **kwargs)
            calls.append(True)
            if len(calls) == 2:
                with repository._connect() as connection:
                    original_upsert(connection, {**repository.get_run("child"), "maintenance_note": "concurrent owner change"})
            return result
        monkeypatch.setattr(finalization, "inspect_seeded_completion_verification", mutate_after_validation)
    if mode == "success":
        final, already = completion.complete_seeded_run(repository, tmp_path, "child")
        assert not already and final["status"] == "succeeded" and final["acceptance_status"] == "failed"
        assert final["acceptance"]["status"] == "failed" and not final["acceptance"]["publishable"]
        assert completion.COMPLETION_FIELD in final
        assert final[completion.VERIFICATION_FIELD]["phase"] == "verified"
        assert final[completion.COMPLETION_FIELD]["version"] == "seeded-tpe-completion-v2"
        complete_files = _files(root)
        loaded = completion.load_completed_seeded_run(reader, tmp_path, "child")
        assert loaded["run"] == final
        assert loaded["evidence"] == final[completion.COMPLETION_FIELD]["evidence"]
        assert completion.complete_seeded_run(repository, tmp_path, "child") == (final, True)
        assert _files(root) == complete_files and repository.get_run("child") == final
        with pytest.raises(ValueError):
            completion.inspect_seeded_completion(reader, tmp_path, "child")
        with pytest.raises(ValueError):
            execute_owned_seeded_publication(repository, tmp_path, "child")
        canceled = CancellationToken()
        canceled.request("cancel historical reload")
        with pytest.raises(CancellationRequested):
            completion.load_completed_seeded_run(reader, tmp_path, "child", cancellation_token=canceled)
    else:
        with pytest.raises(CancellationRequested if mode == "cancel" else AuthorityChangedError):
            completion.complete_seeded_run(repository, tmp_path, "child", cancellation_token=token)
        expected = repository.get_run("child")
        assert expected[completion.VERIFICATION_FIELD]["phase"] == "verified"
        assert expected[completion.FINALIZATION_FIELD]["phase"] == ("canceled" if mode == "cancel" else "finalizing")
        if mode == "race":
            assert expected["maintenance_note"] == "concurrent owner change"
        assert completion.COMPLETION_FIELD not in expected and expected["status"] == "running"
        orphaned = _files(root / "seeded-tpe-completion")
        assert set(orphaned) == {"card.json", "entry.json", "run.json"}
        with pytest.raises(ValueError, match="consumed"):
            completion.complete_seeded_run(repository, tmp_path, "child")
        with pytest.raises(ValueError):
            completion.load_completed_seeded_run(reader, tmp_path, "child")
        assert _files(root / "seeded-tpe-completion") == orphaned
    assert {k: v for k, v in _files(root).items() if k in files} == files
    added = {k.replace("\\", "/") for k in _files(root) if k not in files}
    assert added == {"seeded-tpe-completion/" + name for name in ("card.json", "entry.json", "run.json")} | {
        "seeded-tpe-completion-" + name + ".json" for name in ("source", "start", "proof", "exit")}
    assert _files(tmp_path / "run") == source_files and torch.equal(torch.get_rng_state(), rng)
    if mode == "success":
        model = root / "onnx/blackbox_step.onnx"
        model.write_bytes(model.read_bytes() + b"tampered after completion")
        changed = _files(root)
        with pytest.raises(ValueError):
            completion.load_completed_seeded_run(reader, tmp_path, "child")
        with pytest.raises(ValueError):
            completion.complete_seeded_run(repository, tmp_path, "child")
        assert _files(root) == changed and repository.get_run("child") == final
