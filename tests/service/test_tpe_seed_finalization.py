"""Actual verified completion, consumed failure accounting and immutable reload."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_seed_finalization as finalization
from dsnnml.service.order_repository import AuthorityChangedError, ReadOnlyRunRepository
from dsnnml.service.tpe_seed_completion import (
    COMPLETION_FIELD,
    FINALIZATION_FIELD,
    VERIFICATION_FIELD,
    complete_seeded_run,
    load_completed_seeded_run,
)
from dsnnml.service.tpe_seed_completion_verification import (
    execute_owned_seeded_completion_verification,
)
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_completion import published_completion


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned CPU verified finalization")
@pytest.mark.parametrize("mode", ["success", "cancel", "race"])
def test_verified_finalization_is_consumed_and_reloads(tmp_path, monkeypatch, mode):
    repository = published_completion(tmp_path, monkeypatch)
    execute_owned_seeded_completion_verification(repository, tmp_path, "child")
    _forbid_writes(monkeypatch)
    root = tmp_path / "child"
    before = repository.get_run_with_order("child")
    bill = before["run"][VERIFICATION_FIELD]
    files, source_files = _files(root), _files(tmp_path / "run")
    token = CancellationToken()
    upsert = repository._upsert_run
    if mode == "cancel":
        def cancel_commit(connection, value):
            upsert(connection, value)
            if value.get("status") == "succeeded":
                token.request("cancel verified success before commit")
        monkeypatch.setattr(repository, "_upsert_run", cancel_commit)
    if mode == "race":
        inspect = finalization.inspect_seeded_completion_verification
        calls = []
        def concurrent_change(*args, **kwargs):
            result = inspect(*args, **kwargs)
            calls.append(True)
            if len(calls) == 2:
                with repository._connect() as connection:
                    upsert(connection, {**repository.get_run("child"), "maintenance_note": "concurrent change"})
            return result
        monkeypatch.setattr(finalization, "inspect_seeded_completion_verification", concurrent_change)
    if mode == "success":
        final, already = complete_seeded_run(repository, tmp_path, "child")
        assert not already and final["status"] == "succeeded" and final["acceptance_status"] == "failed"
        assert final[COMPLETION_FIELD]["version"] == "seeded-tpe-completion-v2"
        assert final[VERIFICATION_FIELD] == bill
        cost = final[FINALIZATION_FIELD]
        assert cost["phase"] == "completed" and cost["elapsed_seconds"] > 0
        assert cost["charged_seconds"] == bill["charged_seconds"] + cost["elapsed_seconds"]
        assert cost["remaining_seconds"] == bill["remaining_seconds"] - cost["elapsed_seconds"]
        reader = ReadOnlyRunRepository(repository.db_path)
        completed_files = _files(root)
        assert load_completed_seeded_run(reader, tmp_path, "child")["run"] == final
        assert complete_seeded_run(repository, tmp_path, "child") == (final, True)
        assert _files(root) == completed_files and repository.get_run("child") == final
    else:
        with pytest.raises(CancellationRequested if mode == "cancel" else AuthorityChangedError) as failure:
            complete_seeded_run(repository, tmp_path, "child", cancellation_token=token)
        run = repository.get_run("child")
        assert run["status"] == "running" and COMPLETION_FIELD not in run and run[VERIFICATION_FIELD] == bill
        cost = run[FINALIZATION_FIELD]
        if mode == "cancel":
            assert cost == failure.value.seeded_finalization and cost["phase"] == "canceled"
            assert cost["charged_seconds"] == bill["charged_seconds"] + cost["elapsed_seconds"]
            assert cost["remaining_seconds"] < bill["remaining_seconds"] and cost["files_may_exist"]
        else:
            assert cost["phase"] == "finalizing" and run["maintenance_note"] == "concurrent change"
            assert failure.value.seeded_finalization_error
        orphaned = _files(root / "seeded-tpe-completion")
        assert set(orphaned) == {"card.json", "entry.json", "run.json"}
        with pytest.raises(ValueError, match="consumed"):
            complete_seeded_run(repository, tmp_path, "child")
        with pytest.raises(ValueError):
            load_completed_seeded_run(ReadOnlyRunRepository(repository.db_path), tmp_path, "child")
        assert _files(root / "seeded-tpe-completion") == orphaned and repository.get_run("child") == run
    assert {k: v for k, v in _files(root).items() if not k.replace("\\", "/").startswith("seeded-tpe-completion/")} == files
    assert _files(tmp_path / "run") == source_files
    if mode == "success":
        model = root / "onnx/blackbox_step.onnx"
        model.write_bytes(model.read_bytes() + b"changed after metered completion")
        changed = _files(root)
        with pytest.raises(ValueError):
            load_completed_seeded_run(reader, tmp_path, "child")
        assert _files(root) == changed and repository.get_run("child") == final


@pytest.mark.parametrize('length', [160, 240, 280])
@pytest.mark.parametrize('mode', ['success', 'occupied', 'cancel', 'changed'])
def test_long_finalization_directory(tmp_path, monkeypatch, length, mode):
    """Real file/SQL boundary; synthetic proofs do not certify numerical completion."""

    from dsnnml._paths import io_path
    from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
    from dsnnml.service import tpe_seed_finalization as module
    from dsnnml.service.tpe_seed_completion import (
        COMPLETION_FIELD,
        FINALIZATION_FIELD,
        VERIFICATION_FIELD,
    )
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_tpe_seed_authority import owned

    repository = owned(tmp_path)
    jobs = tmp_path / ('x' * max(1, length - len(str(tmp_path)) - 1))
    root = jobs / 'child'
    io_path(root).mkdir(parents=True)
    directory = root / 'seeded-tpe-completion'
    if mode == 'occupied':
        io_path(directory).mkdir()
        io_path(directory / 'partial').write_bytes(b'preserve')
    bill = dict(phase='verified', settlement_performed=True, run_success_authorized=False,
                charged_seconds=2., remaining_seconds=300., reserved_epochs=8)
    with repository._connect() as connection:
        repository._upsert_run(connection, {**repository.get_run('child'), VERIFICATION_FIELD: bill})
    authorities = [repository.get_run_with_order(name) for name in ('run','child')]
    monkeypatch.setattr(module, 'capture_seeded_retry_chain', lambda *a, **k: authorities)
    evidence = dict(final_card={}, summary={}, acceptance={'status':'not_requested'})
    calls = []

    def inspect(*args, **kwargs):
        calls.append(True)
        result = dict(evidence=evidence, settlement=bill)
        if mode == 'changed' and len(calls) == 2:
            return {**result, 'evidence': {**evidence, 'summary': {'changed': True}}}
        return result

    monkeypatch.setattr(module, 'inspect_seeded_completion_verification', inspect)
    token = CancellationToken()
    upsert = repository._upsert_run

    def cancel_commit(connection, value):
        upsert(connection, value)
        if mode == 'cancel' and value.get('status') == 'succeeded':
            token.request('diagnostic cancel before commit')

    monkeypatch.setattr(repository, '_upsert_run', cancel_commit)
    before = repository.get_run('child')
    files = _files(root)

    def finalize():
        return module.finalize_verified_seeded_run(repository, jobs, 'child', cancellation_token=token)

    if mode == 'occupied':
        with pytest.raises(ValueError, match='unconfirmed files'):
            finalize()
        assert repository.get_run('child') == before and _files(root) == files and not calls
    elif mode == 'success':
        final, reused = finalize()
        assert final['status'] == 'succeeded' and not reused
        assert final[VERIFICATION_FIELD] == bill and len(calls) == 2
        assert set(_files(directory)) == {'card.json', 'entry.json', 'run.json'}
        cost = final[FINALIZATION_FIELD]
        assert cost['charged_seconds'] == bill['charged_seconds'] + cost['elapsed_seconds']
        assert cost['remaining_seconds'] == bill['remaining_seconds'] - cost['elapsed_seconds']
    else:
        with pytest.raises(CancellationRequested if mode == 'cancel' else ValueError,
                           match='cancel' if mode == 'cancel' else 'evidence changed'):
            finalize()
        run = repository.get_run('child')
        assert run['status'] == 'running' and COMPLETION_FIELD not in run
        assert run[VERIFICATION_FIELD] == bill and len(calls) == 2
        cost = run[FINALIZATION_FIELD]
        assert cost['phase'] == ('canceled' if mode == 'cancel' else 'failed')
        assert cost['files_may_exist'] and cost['reserved_epochs'] == bill['reserved_epochs']
        assert cost['charged_seconds'] == bill['charged_seconds'] + cost['elapsed_seconds']
        assert cost['elapsed_seconds'] >= 0
        assert cost['remaining_seconds'] == bill['remaining_seconds'] - cost['elapsed_seconds']
        partial = _files(directory)
        assert set(partial) == ({'card.json', 'entry.json', 'run.json'} if mode == 'cancel' else {'card.json'})
        with pytest.raises(ValueError, match='consumed'):
            module.finalize_verified_seeded_run(repository, jobs, 'child')
        assert _files(directory) == partial and repository.get_run('child') == run
