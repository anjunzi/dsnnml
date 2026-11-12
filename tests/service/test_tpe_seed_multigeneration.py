"""Internal real CPU ancestry/import/settlement, not public API or delivery."""

import json
import os

import pytest

from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import _fingerprint
from dsnnml.service.tpe_seed_completion import complete_seeded_run, load_completed_seeded_run
from dsnnml.service.tpe_seed_delivery_reservation import reserve_seeded_delivery
from dsnnml.service.tpe_seed_dispatch import execute_owned_seeded_retry
from dsnnml.service.tpe_seed_export_dispatch import execute_owned_seeded_export
from dsnnml.service.tpe_seed_preparation import prepare_seeded_retry
from dsnnml.service.tpe_seed_publication_dispatch import execute_owned_seeded_publication
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from dsnnml.service.tpe_seed_retry_failure import (
    close_seeded_retry_training,
    inspect_closed_seeded_training_source,
)
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_authority import owned
from tests.service.test_tpe_seed_dispatch import _crash_after_seed_worker
from tests.service.test_tpe_seed_retry_plan import _partial_seed_worker


def _child(repository, root, source_id, child_id):
    source = repository.get_run_with_order(source_id)
    run = {k: source["run"][k] for k in (
        "order_id", "device", "delivery_options", "root_job_id", "internal_execution_contract")}
    run.update(job_id=child_id, source_job_id=source_id, attempt=source["run"]["attempt"] + 1,
               status="pending", retry_reason="continue", retry_idempotency_key="",
               retry_request_fingerprint=_fingerprint({"source_job_id": source_id, "reason": "continue"}))
    repository.reserve_retry(source=source, initial_run=run)
    run["status"] = "running"
    repository.upsert_run(run)
    (root / child_id).mkdir()
    (root / child_id / "order.json").write_text(json.dumps(source["order"]))
    (root / child_id / "status.json").write_text(json.dumps(run))


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows supervised CPU ancestry")
def test_three_retry_generations_keep_ancestry_and_cumulative_budget(tmp_path, monkeypatch):
    import tests.service.test_tpe_seed_authority as fixtures

    original_order = fixtures.order_fixture
    def order(path):
        value = original_order(path)
        value["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = 600
        return value
    monkeypatch.setattr(fixtures, "order_fixture", order)
    repository = owned(tmp_path, real=True, worker=_partial_seed_worker, max_reserved_epochs=12)
    source_id, child_id = "run", "child"
    pinned = {}
    charged = 0
    for index in range(3):
        pinned[source_id] = (repository.get_run_with_order(source_id), _files(tmp_path / source_id))
        reservation = reserve_seeded_retry(repository, tmp_path, source_id, child_id)
        if index:
            assert reservation["plan"]["authority"]["charged_seconds"] == charged
            assert reservation["plan"]["cost"]["replay_reserved_epochs"] == 1
        prepare_seeded_retry(repository, tmp_path, source_id, child_id)
        if index < 2:
            with monkeypatch.context() as patch:
                patch.setattr("dsnnml.service.tpe_seed_dispatch._seeded_retry_worker", _crash_after_seed_worker)
                with pytest.raises(NodeExecutionError) as error:
                    execute_owned_seeded_retry(repository, tmp_path, child_id)
            assert error.value.seeded_supervised_settlement["phase"] == "execution_interrupted"
            close_seeded_retry_training(repository, tmp_path, child_id, outcome="interrupted", error="owned crash")
            proof = inspect_closed_seeded_training_source(repository, tmp_path, child_id)
            assert proof["charged_seconds"] > charged
            assert proof["inherited_replay_reserved_epochs"] == 1
            charged = proof["charged_seconds"]
        else:
            result = execute_owned_seeded_retry(repository, tmp_path, child_id)
            assert result["settlement"]["phase"] == "trials_completed"
            assert result["settlement"]["reserved_epochs"] == 9
            assert result["settlement"]["charged_seconds"] > charged
            assert repository.get_run(child_id)["status"] == "running"  # No delivery claim.
        for run_id, (record, files) in pinned.items():
            assert repository.get_run_with_order(run_id) == record
            assert _files(tmp_path / run_id) == files
        if index < 2:
            source_id, child_id = child_id, "descendant-" + str(index + 1)
            _child(repository, tmp_path, source_id, child_id)
    reserve_seeded_delivery(repository, tmp_path, child_id)
    execute_owned_seeded_export(repository, tmp_path, child_id)
    execute_owned_seeded_publication(repository, tmp_path, child_id)
    completed, reused = complete_seeded_run(repository, tmp_path, child_id)
    assert completed["status"] == "succeeded" and not reused
    assert completed["tpe_seed_finalization"]["reserved_epochs"] == 9
    final = repository.get_run_with_order(child_id)
    files = _files(tmp_path / child_id)
    assert load_completed_seeded_run(repository, tmp_path, child_id)["run"] == completed
    assert _files(tmp_path / child_id) == files
    for run_id, (record, source_files) in pinned.items():
        assert repository.get_run_with_order(run_id) == record
        assert _files(tmp_path / run_id) == source_files
    root_run = repository.get_run("run")
    with repository._connect() as connection:
        repository._upsert_run(connection, {**root_run, "error": "ancestor changed"})
    with pytest.raises(ValueError):
        inspect_closed_seeded_training_source(repository, tmp_path, "descendant-1")
    with pytest.raises(ValueError):
        load_completed_seeded_run(repository, tmp_path, child_id)
    assert repository.get_run_with_order(child_id) == final
