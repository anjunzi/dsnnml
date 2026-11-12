"""Completion evidence from real CPU delivery without writes or success status."""

import copy
import os

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_seed_completion import inspect_seeded_completion
from dsnnml.service.tpe_seed_delivery_reservation import reserve_seeded_delivery
from dsnnml.service.tpe_seed_dispatch import execute_owned_seeded_retry
from dsnnml.service.tpe_seed_export_dispatch import execute_owned_seeded_export
from dsnnml.service.tpe_seed_preparation import prepare_seeded_retry
from dsnnml.service.tpe_seed_publication_dispatch import execute_owned_seeded_publication
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from dsnnml.service.tpe_seed_settlement import PUBLICATION_SETTLEMENT_FIELD
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_authority import owned
from tests.service.test_tpe_seed_order import order_fixture
from tests.service.test_tpe_seed_retry_plan import _partial_seed_worker


def published_completion(tmp_path, monkeypatch):
    def with_criteria(path):
        order = order_fixture(path)
        order["data_bindings"]["cnn.training_data"].setdefault("metadata", {})["variable_units"] = {
            "mean_temperature": "K", "mean_pressure": "Pa"}
        order["acceptance_criteria"] = [dict(criterion_id=name, metric="r2", operator="gte", threshold=value,
                                            scope="end_to_end" if name == "lenient" else "output.mean_temperature",
                                            unit="1", required=True)
                                        for name, value in (("lenient", -100.), ("strict", 1.))]
        return order
    monkeypatch.setattr("tests.service.test_tpe_seed_authority.order_fixture", with_criteria)
    repository = owned(tmp_path, real=True, worker=_partial_seed_worker, max_reserved_epochs=12)
    reserve_seeded_retry(repository, tmp_path, "run", "child")
    prepare_seeded_retry(repository, tmp_path, "run", "child")
    execute_owned_seeded_retry(repository, tmp_path, "child")
    reserve_seeded_delivery(repository, tmp_path, "child")
    execute_owned_seeded_export(repository, tmp_path, "child")
    execute_owned_seeded_publication(repository, tmp_path, "child")
    return repository


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned CPU completion evidence")
def test_readonly_completion_uses_frozen_acceptance_without_success(tmp_path, monkeypatch):
    repository = published_completion(tmp_path, monkeypatch)
    _forbid_writes(monkeypatch)
    root = tmp_path / "child"
    reader = ReadOnlyRunRepository(repository.db_path)
    before = repository.get_run_with_order("child")
    files, rng = _files(root), torch.get_rng_state().clone()
    evidence = inspect_seeded_completion(reader, tmp_path, "child")
    assert evidence["version"] == "seeded-tpe-completion-evidence-v1"
    assert evidence["acceptance"]["status"] == "failed"
    assert [item["passed"] for item in evidence["acceptance"]["criteria"]] == [True, False]
    assert evidence["acceptance"]["criteria"][0]["actual"] == evidence["summary"]["r2"]
    assert evidence["acceptance"]["criteria"][1]["actual"] == evidence["final_card"]["evaluation"]["per_variable"]["mean_temperature"]["r2"]
    assert evidence["summary"]["acceptance_status"] == "failed" and not evidence["run_success_authorized"]
    assert evidence["reserved_epochs"] == 9
    assert evidence["charged_seconds"] == before["run"][PUBLICATION_SETTLEMENT_FIELD]["charged_seconds"]
    assert evidence["final_card"]["acceptance"] == evidence["acceptance"]
    assert _files(root) == files and torch.equal(torch.get_rng_state(), rng)
    assert repository.get_run_with_order("child") == before and before["run"]["status"] == "running"
    evidence["final_card"]["acceptance"]["status"] = "forged"
    assert evidence["acceptance"]["status"] == "failed"
    token = CancellationToken()
    token.request("stop completion observation")
    with pytest.raises(CancellationRequested):
        inspect_seeded_completion(reader, tmp_path, "child", cancellation_token=token)
    for fault in ("missing", "budget", "succeeded"):
        run = copy.deepcopy(before["run"])
        if fault == "missing":
            run.pop(PUBLICATION_SETTLEMENT_FIELD)
        elif fault == "budget":
            run[PUBLICATION_SETTLEMENT_FIELD]["remaining_seconds"] += 1
        else:
            run["status"] = "succeeded"
        with repository._connect() as connection:
            repository._upsert_run(connection, run)
        with pytest.raises(ValueError):
            inspect_seeded_completion(reader, tmp_path, "child")
        assert repository.get_run("child") == run and _files(root) == files
        with repository._connect() as connection:
            repository._upsert_run(connection, before["run"])
    model = root / "onnx/blackbox_step.onnx"
    model.write_bytes(model.read_bytes() + b"changed")
    changed_files = _files(root)
    with pytest.raises(ValueError):
        inspect_seeded_completion(reader, tmp_path, "child")
    assert _files(root) == changed_files and repository.get_run_with_order("child") == before


@pytest.mark.parametrize('length', [240, 280])
@pytest.mark.parametrize('mode', ['success', 'entry.json', 'run.json', 'card.json'])
def test_long_structural_completion_binding(tmp_path, monkeypatch, length, mode):
    """Real file/SQL boundary; synthetic proofs do not certify numerical completion."""
    import copy
    import hashlib

    from dsnnml._paths import io_path
    from dsnnml.service import tpe_seed_completion as module
    from dsnnml.service.tpe_journal import _bytes
    from dsnnml.service.tpe_seed_finalization import _finalization_report
    from tests.service.test_tpe_seed_authority import owned

    repository = owned(tmp_path)
    jobs = tmp_path / ('x' * max(1, length - len(str(tmp_path)) - 1))
    root = jobs / 'child'
    directory = root / 'seeded-tpe-completion'
    io_path(directory).mkdir(parents=True)
    parent = repository.get_run_with_order('run')
    original = repository.get_run_with_order('child')
    bill = dict(phase='verified', settlement_performed=True, run_success_authorized=False,
                charged_seconds=2., remaining_seconds=300., reserved_epochs=8)
    before_run = {**original['run'], module.VERIFICATION_FIELD: bill}
    published = _bytes({'diagnostic': 'synthetic card'})
    evidence = dict(version='seeded-tpe-completion-evidence-v1', run_id='child',
                    run_success_authorized=False, summary={}, acceptance={'status': 'not_requested'},
                    final_card={}, authority_sha256=module._digest([parent, original]),
                    order_sha256=module._digest(original['order']),
                    publication_sha256=module._digest(before_run.get(module.PUBLICATION_FIELD)),
                    settlement_sha256=module._digest(before_run.get(module.PUBLICATION_SETTLEMENT_FIELD)),
                    published_card_sha256=hashlib.sha256(published).hexdigest())
    entry = dict(version='seeded-tpe-completion-v2', run_id='child', before_run=before_run,
                 evidence=evidence, finished_at='2026-10-27T01:00:00+08:00',
                 final_card_sha256=module._digest(evidence['final_card']),
                 finalization=_finalization_report('child', bill, 'completed', 1.))
    final = module._final_run(entry)
    with repository._connect() as connection:
        repository._upsert_run(connection, final)
    actual = [parent, repository.get_run_with_order('child')]
    monkeypatch.setattr(module, 'capture_delivery_authorities', lambda *a, **k: copy.deepcopy(actual))
    for name, value in [('entry.json', entry), ('run.json', final), ('card.json', evidence['final_card'])]:
        io_path(directory / name).write_bytes(_bytes(value))
    io_path(root / 'card.json').write_bytes(published)
    if mode != 'success':
        io_path(directory / mode).write_bytes(b'{"tampered":true}')
    files = _files(root)
    if mode == 'success':
        found, records, frozen = module._completion_binding(repository, jobs, 'child', None)
        assert found == entry and records == actual and frozen == [parent, original]
    else:
        with pytest.raises(ValueError, match='files differ'):
            module._completion_binding(repository, jobs, 'child', None)
    assert _files(root) == files and repository.get_run('child') == final
