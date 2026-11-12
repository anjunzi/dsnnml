import pytest

from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from dsnnml.service.tpe_order_contract import MULTI_CONTRACT
from tests.service.test_order_repository import _fingerprint, _order


def registered(tmp_path):
    repository = ProductionOrderRepository(tmp_path)
    order = _order()
    run = dict(job_id="run", order_id=order["order_id"], status="pending", attempt=1,
               internal_execution_contract=MULTI_CONTRACT)
    repository.reserve(order=order, job_id="run", request_fingerprint=_fingerprint(repository, order),
                       idempotency_key=None, initial_run=run)
    return repository, run


@pytest.mark.parametrize("contract", [None, "cnn-tpe-order-v1", "cnn-seeded-tpe-order-v1", "other"])
def test_ordinary_writer_cannot_downgrade_vector_contract(tmp_path, contract):
    repository, run = registered(tmp_path)
    changed = dict(run)
    if contract is None:
        changed.pop("internal_execution_contract")
    else:
        changed["internal_execution_contract"] = contract
    with pytest.raises(OrderConflictError, match="immutable owner"):
        repository.upsert_run(changed)
    assert repository.get_run("run") == run


@pytest.mark.parametrize("addition", [{}, {"tpe_completion": {"forged": True}}])
def test_ordinary_writer_cannot_forge_vector_success(tmp_path, addition):
    repository, run = registered(tmp_path)
    with pytest.raises(OrderConflictError, match="owning completion"):
        repository.upsert_run({**run, **addition, "status": "succeeded"})
    assert repository.get_run("run") == run


def test_ordinary_writer_cannot_create_unadmitted_vector_run(tmp_path):
    repository = ProductionOrderRepository(tmp_path)
    with pytest.raises(OrderConflictError, match="owner admission"):
        repository.upsert_run(dict(job_id="unowned", status="pending", internal_execution_contract=MULTI_CONTRACT))
    assert repository.get_run("unowned") is None


def test_vector_configuration_preview_never_registers_or_dispatches(tmp_path, monkeypatch):
    from dsnnml.service import tpe_admission
    from dsnnml.service.job_manager import JobManager
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_tpe_admission import prepared
    from tests.training.test_tpe_multi_objective_replay import specification

    manager = JobManager(tmp_path)
    try:
        order, _, root = prepared(tmp_path)
        order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
            specification()["multi_objective"])
        monkeypatch.setattr(tpe_admission, "require_tpe_runtime", lambda _: {"optuna": "4.5.0"})
        before = _files(root)
        report = tpe_admission.preview_multi(manager, order)
        assert report["contract"] == MULTI_CONTRACT
        assert report["configuration_valid"] and report["data_validation"] == "not_performed"
        assert not report["writes_performed"] and not report["dispatch_authorized"]
        assert not manager._orders.list_runs() and not manager._futures
        assert _files(root) == before
        with pytest.raises(ValueError):
            tpe_admission.submit(manager, order, idempotency_key="no-implicit-admission")
        assert not manager._orders.list_runs()
    finally:
        manager.shutdown()
