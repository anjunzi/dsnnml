"""Real root reservation read-only proof reuse; no execution permission reuse."""

import os

import pytest


@pytest.mark.skipif(os.name != "nt", reason="Actual owned Windows CPU root")
def test_root_reservation_reuses_only_within_one_observation(tmp_path):
    import torch

    from dsnnml.service import cnn_execution
    from dsnnml.service.order_repository import ReadOnlyRunRepository
    from dsnnml.service.tpe_delivery_audit import audit_scope
    from dsnnml.service.tpe_seed_root_delivery import (
        load_seeded_root_reservation,
        reserve_seeded_root_delivery,
    )
    from dsnnml.service.tpe_seed_root_execution import execute_owned_seeded_root
    from scripts.profile_tpe_delivery_audit import measure
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_tpe_seed_root_execution import registered_root

    repository = registered_root(tmp_path)
    execute_owned_seeded_root(repository, tmp_path, "run")
    reserved = reserve_seeded_root_delivery(repository, tmp_path, "run")
    reader = ReadOnlyRunRepository(repository.db_path)
    before, files = repository.get_run_with_order("run"), _files(tmp_path / "run")

    def once():
        assert load_seeded_root_reservation(reader, tmp_path, "run") == reserved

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
    assert repository.get_run_with_order("run") == before
    assert _files(tmp_path / "run") == files

    # A valid-JSON byte change must invalidate reuse even if parsed fields agree.
    # Data is outside the Run tree and must be fenced by the identity guard.
    for path in (tmp_path / "run/status.json", tmp_path / "data.npz"):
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

    from dsnnml.domain.cancellation import CancellationRequested, CancellationToken

    token = CancellationToken()

    @audit_scope
    def canceled():
        load_seeded_root_reservation(reader, tmp_path, "run", cancellation_token=token)
        token.request("cancel read-only observation")
        with pytest.raises(CancellationRequested):
            load_seeded_root_reservation(reader, tmp_path, "run", cancellation_token=token)

    measure(canceled, cnn_execution, torch)
    assert repository.get_run_with_order("run") == before
    assert _files(tmp_path / "run") == files
