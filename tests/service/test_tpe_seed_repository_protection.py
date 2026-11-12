"""Ordinary status writers cannot invent or erase seeded authority records."""

import pytest

from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from dsnnml.service.tpe_seed_authority import SEED_RETRY_FIELD
from dsnnml.service.tpe_seed_completion import (
    COMPLETION_FIELD,
    FINALIZATION_FIELD,
    VERIFICATION_FIELD,
)
from dsnnml.service.tpe_seed_root_completion_verification import ROOT_VERIFICATION_FIELD
from dsnnml.service.tpe_seed_root_delivery import ROOT_DELIVERY_FIELD
from dsnnml.service.tpe_seed_root_export_settlement import ROOT_EXPORT_SETTLEMENT_FIELD
from dsnnml.service.tpe_seed_root_finalization import ROOT_COMPLETION_FIELD, ROOT_FINALIZATION_FIELD
from dsnnml.service.tpe_seed_root_finalization_settlement import ROOT_FINALIZATION_SETTLEMENT_FIELD
from dsnnml.service.tpe_seed_root_publication import ROOT_PUBLICATION_FIELD
from dsnnml.service.tpe_seed_root_publication_settlement import ROOT_PUBLICATION_SETTLEMENT_FIELD
from dsnnml.service.tpe_seed_settlement import (
    DELIVERY_FIELD,
    EXPORT_SETTLEMENT_FIELD,
    PUBLICATION_FIELD,
    PUBLICATION_SETTLEMENT_FIELD,
    SETTLEMENT_FIELD,
)
from tests.service.test_order_repository import _fingerprint, _order


@pytest.mark.parametrize("attempt,field", [(1, ROOT_COMPLETION_FIELD), (2, COMPLETION_FIELD)])
def test_seeded_success_requires_owner_and_cannot_be_rewritten(tmp_path, attempt, field):
    repository = ProductionOrderRepository(tmp_path)
    order = _order()
    run = dict(job_id="run", order_id=order["order_id"], status="running", attempt=attempt,
               internal_execution_contract="cnn-seeded-tpe-order-v1")
    repository.reserve(order=order, job_id="run", request_fingerprint=_fingerprint(repository, order),
                       idempotency_key=None, initial_run={**run, "status": "pending"})
    repository.upsert_run(run)
    for addition in ({}, {field: {"forged": True}}):
        with pytest.raises(OrderConflictError, match="owning completion"):
            repository.upsert_run({**run, **addition, "status": "succeeded"})
        assert repository.get_run("run") == run
    # Simulated owner commit for repository policy only, not delivery proof.
    completed = {**run, "status": "succeeded", field: {"owner_committed": True}}
    with repository._connect() as connection:
        repository._upsert_run(connection, completed)
    repository.upsert_run(completed)
    for change in ({"status": "running"}, {"error": "replacement"}):
        with pytest.raises(OrderConflictError, match="immutable"):
            repository.upsert_run({**completed, **change})
        assert repository.get_run("run") == completed


@pytest.mark.parametrize("field", [SEED_RETRY_FIELD, SETTLEMENT_FIELD, DELIVERY_FIELD, EXPORT_SETTLEMENT_FIELD,
                                 PUBLICATION_FIELD, PUBLICATION_SETTLEMENT_FIELD, COMPLETION_FIELD, VERIFICATION_FIELD, FINALIZATION_FIELD, ROOT_DELIVERY_FIELD, ROOT_EXPORT_SETTLEMENT_FIELD, ROOT_PUBLICATION_FIELD, ROOT_PUBLICATION_SETTLEMENT_FIELD, ROOT_VERIFICATION_FIELD, ROOT_COMPLETION_FIELD, ROOT_FINALIZATION_FIELD, ROOT_FINALIZATION_SETTLEMENT_FIELD])
def test_status_writer_preserves_only_owner_committed_fields(tmp_path, field):
    repository = ProductionOrderRepository(tmp_path)
    order = _order()
    repository.reserve(order=order, job_id="run", request_fingerprint=_fingerprint(repository, order),
                       idempotency_key=None)
    run = dict(job_id="run", order_id=order["order_id"], status="running")
    repository.upsert_run({**run, field: {"forged": True}})
    assert field not in repository.get_run("run")
    trusted = {"owner_committed": True}
    with repository._connect() as connection:
        repository._upsert_run(connection, {**run, field: trusted})
    for stale in (run, {**run, field: None}, {**run, field: {"replacement": True}}):
        repository.upsert_run(stale)
        assert repository.get_run("run")[field] == trusted
