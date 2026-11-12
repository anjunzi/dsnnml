"""Actual delivery-only child preserves failed parents and training budgets."""

import json
import os
import time

import pytest

from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_seed_completion import complete_seeded_run, load_completed_seeded_run
from dsnnml.service.tpe_seed_delivery_failure import close_seeded_delivery_failure
from dsnnml.service.tpe_seed_delivery_recovery import (
    inspect_seeded_delivery_recovery,
    prepare_seeded_delivery_recovery,
)
from dsnnml.service.tpe_seed_delivery_reservation import reserve_seeded_delivery
from dsnnml.service.tpe_seed_delivery_source import RECOVERY_FIELD
from dsnnml.service.tpe_seed_dispatch import execute_owned_seeded_retry
from dsnnml.service.tpe_seed_export_dispatch import execute_owned_seeded_export
from dsnnml.service.tpe_seed_preparation import prepare_seeded_retry
from dsnnml.service.tpe_seed_publication_dispatch import execute_owned_seeded_publication
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_authority import owned
from tests.service.test_tpe_seed_export_dispatch import (
    _failed_export_worker,
    _no_training_export_worker,
)
from tests.service.test_tpe_seed_multigeneration import _child
from tests.service.test_tpe_seed_publication_dispatch import _no_training_publication_worker
from tests.service.test_tpe_seed_retry_plan import _partial_seed_worker


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows CPU delivery-only recovery")
@pytest.mark.parametrize("outcome", ["success", "tampered", "budget"])
def test_new_run_delivers_without_training_or_refunding_budget(tmp_path, monkeypatch, outcome):
    import tests.service.test_tpe_seed_authority as fixtures

    original = fixtures.order_fixture
    def order(path):
        value = original(path)
        value["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = 1800
        return value
    monkeypatch.setattr(fixtures, "order_fixture", order)
    repository = owned(tmp_path, real=True, worker=_partial_seed_worker, max_reserved_epochs=12)
    reserve_seeded_retry(repository, tmp_path, "run", "child")
    prepare_seeded_retry(repository, tmp_path, "run", "child")
    execute_owned_seeded_retry(repository, tmp_path, "child")
    reserve_seeded_delivery(repository, tmp_path, "child")
    with monkeypatch.context() as patch:
        patch.setattr("dsnnml.service.tpe_seed_export_dispatch._seeded_export_worker", _failed_export_worker)
        with pytest.raises(NodeExecutionError):
            execute_owned_seeded_export(repository, tmp_path, "child")
    close_seeded_delivery_failure(repository, tmp_path, "child", error="owned export failure")
    pinned = {key: (repository.get_run_with_order(key), _files(tmp_path / key)) for key in ("run", "child")}
    _child(repository, tmp_path, "child", "delivery")
    prepared = prepare_seeded_delivery_recovery(repository, tmp_path, "child", "delivery")
    assert prepared["reserved_epochs"] == 9 and not prepared["training_performed"]
    assert prepared["charged_seconds"] > repository.get_run("child")["tpe_seed_export_settlement"]["charged_seconds"]
    assert {key for key in repository.get_run("delivery") if key.startswith("tpe_")} == {RECOVERY_FIELD}
    if outcome == "tampered":
        paths = [tmp_path / "delivery/seeded-tpe-delivery-recovery.json",
                 tmp_path / "child/seeded-tpe-delivery-failure-completion/entry.json"]
        for path in paths:
            saved = path.read_bytes()
            changed = json.loads(saved)
            if "terminal" in changed:
                changed["terminal"]["reserved_epochs"] -= 1
            else:
                changed["evidence"]["reserved_epochs"] -= 1
            path.write_text(json.dumps(changed), encoding="utf-8")
            try:
                with pytest.raises(ValueError):
                    inspect_seeded_delivery_recovery(repository, tmp_path, "delivery")
            finally:
                path.write_bytes(saved)
        assert not list((tmp_path / "delivery").rglob("*.onnx"))
        for key, (record, files) in pinned.items():
            assert repository.get_run_with_order(key) == record and _files(tmp_path / key) == files
        return
    if outcome == "budget":
        tick = [time.monotonic()]
        def elapsed_clock():
            tick[0] += 20
            return tick[0]
        with monkeypatch.context() as patch:
            patch.setattr(time, "monotonic", elapsed_clock)
            with pytest.raises(TimeoutError):
                reserve_seeded_delivery(repository, tmp_path, "delivery")
        state = repository.get_run("delivery")
        bill = state["tpe_seed_delivery_reservation"]
        assert bill["phase"] == "verification_failed"
        assert bill["remaining_seconds"] == 0 and bill["reserved_epochs"] == 9
        assert bill["charged_seconds"] >= prepared["charged_seconds"] + prepared["remaining_seconds"]
        assert "tpe_seed_supervised_settlement" not in state
        assert not list((tmp_path / "delivery").rglob("*.onnx"))
        for key, (record, files) in pinned.items():
            assert repository.get_run_with_order(key) == record and _files(tmp_path / key) == files
        return
    monkeypatch.setattr("dsnnml.service.tpe_seed_export_dispatch._seeded_export_worker", _no_training_export_worker)
    monkeypatch.setattr("dsnnml.service.tpe_seed_publication_dispatch._seeded_publication_worker", _no_training_publication_worker)
    reserve_seeded_delivery(repository, tmp_path, "delivery")
    execute_owned_seeded_export(repository, tmp_path, "delivery")
    execute_owned_seeded_publication(repository, tmp_path, "delivery")
    completed, reused = complete_seeded_run(repository, tmp_path, "delivery")
    assert completed["status"] == "succeeded" and not reused
    assert completed["tpe_seed_finalization"]["reserved_epochs"] == 9
    assert "tpe_seed_supervised_settlement" not in completed
    assert load_completed_seeded_run(repository, tmp_path, "delivery")["run"] == completed
    for key, (record, files) in pinned.items():
        assert repository.get_run_with_order(key) == record
        assert _files(tmp_path / key) == files
