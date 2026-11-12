"""CPU preparation continuation retains failed imports and cumulative cost."""

import os

import pytest

from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_seed_authority import SEED_RETRY_FIELD
from dsnnml.service.tpe_seed_completion import complete_seeded_run, load_completed_seeded_run
from dsnnml.service.tpe_seed_delivery_reservation import reserve_seeded_delivery
from dsnnml.service.tpe_seed_dispatch import execute_owned_seeded_retry
from dsnnml.service.tpe_seed_export_dispatch import execute_owned_seeded_export
from dsnnml.service.tpe_seed_preparation import prepare_seeded_retry
from dsnnml.service.tpe_seed_preparation_failure import close_seeded_preparation_failure
from dsnnml.service.tpe_seed_publication_dispatch import execute_owned_seeded_publication
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_authority import owned
from tests.service.test_tpe_seed_multigeneration import _child
from tests.service.test_tpe_seed_retry_plan import _partial_seed_worker


@pytest.mark.skipif(os.name != "nt", reason="Actual owned Windows CPU recovery")
@pytest.mark.parametrize("budget", [12, 8])
def test_preparation_failure_continues_from_training_ancestor(tmp_path, monkeypatch, budget):
    import tests.service.test_tpe_seed_authority as fixtures

    original_order = fixtures.order_fixture
    def order(path):
        value = original_order(path)
        value["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = 600
        return value
    monkeypatch.setattr(fixtures, "order_fixture", order)
    repository = owned(tmp_path, real=True, worker=_partial_seed_worker, max_reserved_epochs=budget)
    reserve_seeded_retry(repository, tmp_path, "run", "child")

    def fail(*args, **kwargs):
        partial = tmp_path / "child/tpe"
        partial.mkdir()
        (partial / "partial.txt").write_text("partial import must never be reused")
        raise OSError("injected partial import")

    with monkeypatch.context() as patch:
        patch.setattr("dsnnml.service.tpe_seed_preparation.import_seeded_search", fail)
        with pytest.raises(OSError):
            prepare_seeded_retry(repository, tmp_path, "run", "child")
    close_seeded_preparation_failure(repository, tmp_path, "child", error="injected partial import")
    pinned = {key: (repository.get_run_with_order(key), _files(tmp_path / key)) for key in ("run", "child")}
    failed = repository.get_run("child")[SEED_RETRY_FIELD]
    _child(repository, tmp_path, "child", "next")
    reservation = reserve_seeded_retry(repository, tmp_path, "child", "next")
    authority = reservation["plan"]["authority"]
    assert authority["source_run_id"] == "child"
    assert authority["stopped"]["numerical_source_run_id"] == "run"
    assert authority["charged_seconds"] == failed["charged_seconds"]
    assert reservation["plan"]["cost"]["replay_reserved_epochs"] == 2
    assert reservation["reserved_epochs"] == 4
    prepared = prepare_seeded_retry(repository, tmp_path, "child", "next")
    assert prepared["import"]["import_verified"]
    assert not (tmp_path / "next/tpe/partial.txt").exists()
    if budget == 8:
        with pytest.raises(NodeExecutionError) as caught:
            execute_owned_seeded_retry(repository, tmp_path, "next")
        bill = caught.value.seeded_supervised_settlement
        assert bill["phase"] == "execution_failed" and bill["reserved_epochs"] == 8
        assert bill["charged_seconds"] > failed["charged_seconds"]
        assert not list((tmp_path / "next").rglob("*.onnx"))
        for key, (record, files) in pinned.items():
            assert repository.get_run_with_order(key) == record
            assert _files(tmp_path / key) == files
        return
    result = execute_owned_seeded_retry(repository, tmp_path, "next")
    assert result["settlement"]["phase"] == "trials_completed"
    assert result["settlement"]["reserved_epochs"] == 10
    assert result["settlement"]["charged_seconds"] > failed["charged_seconds"]
    reserve_seeded_delivery(repository, tmp_path, "next")
    execute_owned_seeded_export(repository, tmp_path, "next")
    execute_owned_seeded_publication(repository, tmp_path, "next")
    completed, reused = complete_seeded_run(repository, tmp_path, "next")
    assert completed["status"] == "succeeded" and not reused
    assert completed["tpe_seed_finalization"]["reserved_epochs"] == 10
    assert load_completed_seeded_run(repository, tmp_path, "next")["run"] == completed
    for key, (record, files) in pinned.items():
        assert repository.get_run_with_order(key) == record
        assert _files(tmp_path / key) == files
    receipt = tmp_path / "child/seeded-tpe-preparation-terminal.json"
    receipt.write_text("{}")
    with pytest.raises(ValueError):
        load_completed_seeded_run(repository, tmp_path, "next")
