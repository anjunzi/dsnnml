"""Owner observation only: synthetic budgets are not numerical recovery proofs."""

import os

import pytest

from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_delivery_preparation_supervision import (
    TPEDeliveryPreparationStopRecorder,
    inspect_delivery_preparation_stopped,
)
from dsnnml.service.tpe_delivery_recovery import FIELD
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    prepare_multi_tpe_order,
    prepare_tpe_order,
)
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_supervision import _crashed, _success, prepared, simulated_stop


def setup(tmp_path, stage, *, multi=False):
    order, _, _ = prepared(tmp_path)
    if multi:
        from tests.training.test_tpe_multi_objective_replay import specification

        order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = specification()["multi_objective"]
    repository = ProductionOrderRepository(tmp_path)
    root = {"job_id": "run", "order_id": order["order_id"], "status": "pending", "device": "cpu",
            "root_job_id": "run", "source_job_id": "", "attempt": 1,
            "delivery_options": {}, "internal_execution_contract": MULTI_CONTRACT if multi else CONTRACT}
    repository.reserve(order=order, job_id="run", request_fingerprint="preparation-observation",
                       idempotency_key=None, initial_run=root)
    root = {**root, "status": "failed"}
    budget = {"charged_seconds": 10., "remaining_seconds": 110., "reserved_epochs": 2,
              "settlement_performed": True}
    with repository._connect() as connection:
        repository._upsert_run(connection, {**root, "tpe_export_settlement": budget})
    source = repository.get_run_with_order("run")
    target = {k: v for k, v in child(source, "prepare-observation").items() if not k.startswith("tpe_")}
    repository.reserve_retry(source=source, initial_run=target)
    target = {**target, "status": "running"}
    if stage == "preparation":
        target[FIELD] = {"version": "tpe-delivery-recovery-reservation-v1", "phase": "reserved",
                         "source_run_id": "run", "child_run_id": target["job_id"],
                         "recovery_authorized": False, **{k: budget[k] for k in (
                             "charged_seconds", "remaining_seconds", "reserved_epochs")}}
    with repository._connect() as connection:
        repository._upsert_run(connection, target)
    workspace = tmp_path / target["job_id"]
    workspace.mkdir()
    context = (prepare_multi_tpe_order if multi else prepare_tpe_order)(order, workspace, target["job_id"])["context"]
    request = NodeExecutionRequest(f"{target['job_id']}:{context.stage_id}:{context.node_id}",
                                   context.envelope, context.runtime)
    return repository, order, request, workspace


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("crashed", [False, True])
def test_real_owner_observation_without_training_or_stage_authorization(tmp_path, stage, crashed):
    repository, order, request, root = setup(tmp_path, stage)
    owner = TPEDeliveryPreparationStopRecorder(repository, request, order, stage=stage)
    original = repository.get_run_with_order(request.runtime.run_id)
    runners = NodeRunnerRegistry()
    runners.register(FunctionNodeRunner("CNNFieldEncoder", _crashed if crashed else _success))

    def run():
        return NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
            runners, request, before_process_start=owner.arm, on_process_stopped=owner.record)
    if crashed:
        with pytest.raises(NodeExecutionError):
            run()
    else:
        run()
    report = inspect_delivery_preparation_stopped(request, order, owner.baseline, stage=stage)
    assert report["exitcode"] == (85 if crashed else 0)
    assert report["elapsed_seconds_upper_bound"] > 0 and not report["timed_out"]
    assert not report["recovery_authorized"] and not report["settlement_performed"]
    assert report["stage"] == stage and report["tree_exit_status"] == "observed_empty_owned_job"
    assert repository.get_run_with_order(request.runtime.run_id) == original
    assert not (root / "tpe-delivery-recovery").exists()
    with pytest.raises(ValueError):
        owner.arm()
    with pytest.raises(ValueError):
        owner.record(simulated_stop())
    with pytest.raises(ValueError):
        TPEDeliveryPreparationStopRecorder(repository, request, order, stage=stage).arm()


@pytest.mark.parametrize("stage", ["verification", "preparation"])
def test_start_change_and_tampered_intent_do_not_produce_stop(tmp_path, stage):
    repository, order, request, root = setup(tmp_path, stage)
    owner = TPEDeliveryPreparationStopRecorder(repository, request, order, stage=stage)
    before = repository.get_run("run")
    repository.upsert_run({**before, "diagnostic_change": True})
    with pytest.raises(ValueError):
        owner.arm()
    assert not tuple(root.glob("tpe-delivery-*.json"))
    with repository._connect() as connection:
        repository._upsert_run(connection, before)
    owner.arm()
    (root / f"tpe-delivery-{stage}-start.json").write_text("{}")
    with pytest.raises(ValueError):
        owner.record(simulated_stop())
    assert not (root / f"tpe-delivery-{stage}-exit.json").exists()


@pytest.mark.parametrize("stage", ["verification", "preparation"])
def test_unarmed_invalid_or_wrong_stage_evidence_rejected(tmp_path, stage):
    repository, order, request, root = setup(tmp_path, stage)
    owner = TPEDeliveryPreparationStopRecorder(repository, request, order, stage=stage)
    with pytest.raises(ValueError):
        owner.record(simulated_stop())
    owner.arm()
    bad = simulated_stop()
    bad["tree"]["active_processes"] = 1
    with pytest.raises(ValueError):
        owner.record(bad)
    assert not (root / f"tpe-delivery-{stage}-exit.json").exists()
    with pytest.raises(ValueError):
        inspect_delivery_preparation_stopped(request, order, owner.baseline,
            stage="preparation" if stage == "verification" else "verification")


@pytest.mark.parametrize("stage", ["verification", "preparation"])
def test_exit_observation_survives_authority_change_but_grants_nothing(tmp_path, stage):
    repository, order, request, _ = setup(tmp_path, stage)
    owner = TPEDeliveryPreparationStopRecorder(repository, request, order, stage=stage)
    owner.arm()
    repository.upsert_run({**repository.get_run("run"), "status": "canceled"})
    # Callback-schema test, not a claim of a real process exit.
    owner.record(simulated_stop())
    report = inspect_delivery_preparation_stopped(request, order, owner.baseline, stage=stage)
    assert not report["settlement_performed"] and not report["recovery_authorized"]
    assert "current_authorities" in report["pending_checks"]
    assert repository.get_run("run")["status"] == "canceled"


def test_preparation_supervision_implementation_is_pinned(tmp_path):
    import hashlib
    from pathlib import Path

    from dsnnml.service import tpe_delivery_preparation_supervision
    from dsnnml.service.tpe_cnn_execution import tpe_search_identity

    order, request, root = prepared(tmp_path)
    specification = prepare_tpe_order(order, root, request.runtime.run_id)
    _, data = tpe_search_identity(specification["context"], specification["spec"],
                                  specification["timeout_seconds"], specification["max_reserved_epochs"])
    path = Path(tpe_delivery_preparation_supervision.__file__)
    assert data["implementation"][path.name] == hashlib.sha256(path.read_bytes()).hexdigest()
