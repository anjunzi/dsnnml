"""Real delivery import proof: local reuse is never recovery permission."""

import os

import pytest


@pytest.mark.skipif(os.name != "nt", reason="Actual owned Windows CPU root")
def test_import_proof_reuses_only_identical_observation(tmp_path, monkeypatch):
    import torch

    from dsnnml.service import cnn_execution
    from dsnnml.service import tpe_seed_root_export_supervision as export
    from dsnnml.service.node_runner import NodeExecutionError
    from dsnnml.service.order_repository import ReadOnlyRunRepository
    from dsnnml.service.tpe_delivery_audit import audit_scope
    from dsnnml.service.tpe_seed_delivery_recovery import (
        inspect_seeded_delivery_recovery,
        prepare_seeded_delivery_recovery,
    )
    from dsnnml.service.tpe_seed_root_delivery import reserve_seeded_root_delivery
    from dsnnml.service.tpe_seed_root_delivery_failure import close_seeded_root_delivery_failure
    from dsnnml.service.tpe_seed_root_execution import execute_owned_seeded_root
    from scripts.profile_tpe_delivery_audit import measure
    from tests.service import test_tpe_seed_root_execution as fixtures
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_tpe_seed_multigeneration import _child
    from tests.service.test_tpe_seed_root_export_supervision import _failed_export

    original_order = fixtures.order_fixture

    def order(path):
        value = original_order(path)
        value["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = 3600
        return value

    monkeypatch.setattr(fixtures, "order_fixture", order)
    repository = fixtures.registered_root(tmp_path)
    execute_owned_seeded_root(repository, tmp_path, "run")
    reserve_seeded_root_delivery(repository, tmp_path, "run")
    with monkeypatch.context() as patch:
        patch.setattr(export, "_root_export_worker", _failed_export)
        with pytest.raises(NodeExecutionError):
            export.execute_owned_root_export(repository, tmp_path, "run")
    close_seeded_root_delivery_failure(repository, tmp_path, "run", error="test export failure")
    _child(repository, tmp_path, "run", "delivery")
    prepared = prepare_seeded_delivery_recovery(repository, tmp_path, "run", "delivery")
    reader = ReadOnlyRunRepository(repository.db_path)
    before = {key: (reader.get_run_with_order(key), _files(tmp_path / key)) for key in ("run", "delivery")}

    def once(**kwargs):
        result = inspect_seeded_delivery_recovery(reader, tmp_path, "delivery", **kwargs)
        assert result == prepared and result["training_performed"] is False
        result["source"]["charged_seconds"] = -1  # Returned objects must be detached.

    @audit_scope
    def twice():
        once()
        once()

    single, _ = measure(once, cnn_execution, torch)
    repeated, _ = measure(twice, cnn_execution, torch)
    assert single["numerical_calls"] > 0
    assert repeated["numerical_calls"] == single["numerical_calls"]
    separate, _ = measure(once, cnn_execution, torch)
    assert separate["numerical_calls"] == single["numerical_calls"]

    for path in (tmp_path / "run/status.json", tmp_path / "delivery/status.json", tmp_path / "data.npz"):
        original = path.read_bytes()

        @audit_scope
        def changed():
            once()
            try:
                path.write_bytes(original + b"\n")
                with pytest.raises(ValueError):
                    once()
            finally:
                path.write_bytes(original)

        measure(changed, cnn_execution, torch)

    @audit_scope
    def different_phases():
        once()
        for modes in ({"_delivery_claim": {"phase": "invalid"}},
                      {"_publication_claim": {"phase": "invalid"}}, {"_closed_status": "failed"}):
            with pytest.raises(ValueError):
                once(**modes)

    measure(different_phases, cnn_execution, torch)

    from dsnnml.domain.cancellation import CancellationRequested, CancellationToken

    @audit_scope
    def canceled():
        token = CancellationToken()
        once(cancellation_token=token)
        token.request("cancel import proof observation")
        with pytest.raises(CancellationRequested):
            once(cancellation_token=token)

    measure(canceled, cnn_execution, torch)
    for key, (record, files) in before.items():
        assert reader.get_run_with_order(key) == record
        assert _files(tmp_path / key) == files
