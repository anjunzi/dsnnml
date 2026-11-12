"""Real closed preparation source: reuse never grants recovery or drops proof."""
import os
from functools import partial

import pytest


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows-owned CPU preparation source")
def test_closed_preparation_read_is_identity_bound_and_operation_local(tmp_path, monkeypatch):
    import torch

    from dsnnml._paths import io_path
    from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
    from dsnnml.service import cnn_execution
    from dsnnml.service import tpe_multi_root_dispatch as dispatch
    from dsnnml.service import tpe_retry_preparation_supervision as preparation
    from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionRequest
    from dsnnml.service.order_repository import ReadOnlyRunRepository
    from dsnnml.service.tpe_delivery_audit import audit_scope
    from dsnnml.service.tpe_failure_completion import close_multi_root_training_failure, close_multi_training_retry_failure
    from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order
    from dsnnml.service.tpe_root_dispatch import _execute
    from scripts.profile_tpe_delivery_audit import measure
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_tpe_multi_retry_plan import _stop
    from tests.service.test_tpe_multi_retry_preparation_failure_cpu import _fault_worker
    from tests.service.test_tpe_multi_retry_registration import _status
    from tests.service.test_tpe_multi_root_dispatch import setup
    from tests.service.test_tpe_retry_registration import child

    repository, root = setup(tmp_path)
    monkeypatch.setattr(dispatch, "_search_worker", partial(_stop, completed=False))
    with pytest.raises(NodeExecutionError):
        dispatch.execute_multi_root_delivery(repository, tmp_path, "run")
    close_multi_root_training_failure(repository, tmp_path, "run", error="synthetic epoch stop")
    source = repository.get_run_with_order("run")
    proposal = child(source, "closed-preparation-read")
    repository.reserve_retry(source=source, initial_run=proposal)
    workspace = tmp_path / proposal["job_id"]
    _status(repository, workspace, proposal, "running")
    context = prepare_multi_tpe_order(source["order"], workspace, workspace.name)["context"]
    request = NodeExecutionRequest(f"{workspace.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = preparation.MultiTPERetryPreparationStopRecorder(repository, request, source["order"], stage="verification")
    with pytest.raises(NodeExecutionError):
        _execute(request, partial(_fault_worker, stage="verification", mode="failed"), owner, 30., None)
    bill, _ = preparation.settle_multi_retry_preparation_failure(
        repository, request, source["order"], owner.baseline, stage="verification", mode="failed")
    close_multi_training_retry_failure(repository, tmp_path, workspace.name, error="synthetic verification failure")
    reader = ReadOnlyRunRepository(repository.db_path)
    expected_identity = bill["source_identity"]
    before = {key: (reader.get_run_with_order(key), _files(tmp_path / key)) for key in ("run", workspace.name)}
    values = []

    def once(identity=expected_identity, **kwargs):
        result = preparation.inspect_closed_multi_retry_preparation_source(
            reader, workspace, workspace.name, identity, **kwargs)
        assert result["checkpoint_source_run_id"] == "run"
        assert result["charged_seconds"] == bill["charged_seconds"]
        assert result["remaining_seconds"] == bill["remaining_seconds"]
        assert result["reserved_epochs"] == bill["reserved_epochs"]
        assert result["recovery_authorized"] is False
        values.append(result.copy())
        result["charged_seconds"] = -1  # Caller changes must not poison a later read.

    single, _ = measure(once, cnn_execution, torch)
    assert single["numerical_calls"] == single["distinct_validations"] == 1

    @audit_scope
    def twice():
        once()
        once()

    repeated, _ = measure(twice, cnn_execution, torch)
    assert repeated["numerical_calls"] == 1

    @audit_scope
    def different_identity():
        once()
        with pytest.raises(ValueError, match="budget or numerical ancestor differs"):
            once(identity="0" * 64)

    measure(different_identity, cnn_execution, torch)
    separate, _ = measure(once, cnn_execution, torch)
    assert separate["numerical_calls"] == 1
    assert all(value == values[0] for value in values)

    for path in (root / "order.json", workspace / "status.json", tmp_path / "data.npz"):
        access = io_path(path)
        original = access.read_bytes()

        @audit_scope
        def changed():
            once()
            try:
                access.write_bytes(original + b"\n")
                with pytest.raises(ValueError):
                    once()
            finally:
                access.write_bytes(original)

        measure(changed, cnn_execution, torch)

    @audit_scope
    def canceled():
        token = CancellationToken()
        once(cancellation_token=token)
        token.request("cancel preparation read")
        with pytest.raises(CancellationRequested):
            once(cancellation_token=token)

    measure(canceled, cnn_execution, torch)
    for key, (record, files) in before.items():
        assert reader.get_run_with_order(key) == record
        assert _files(tmp_path / key) == files
