"""Owned vector stage probes, not numerical recovery or settlement tests."""

import os

import pytest

from dsnnml.service.node_runner import FunctionNodeRunner, NodeExecutionError, NodeRunnerRegistry
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.tpe_delivery_preparation_supervision import (
    MultiTPEDeliveryPreparationStopRecorder,
    TPEDeliveryPreparationStopRecorder,
    inspect_delivery_preparation_stopped,
    inspect_multi_delivery_preparation_stopped,
)
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_delivery_preparation_supervision import setup
from tests.service.test_tpe_supervision import _crashed, _success, simulated_stop


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("crashed", [False, True])
def test_vector_owned_stage_stop_never_grants_recovery(tmp_path, stage, crashed):
    repository, order, request, root = setup(tmp_path, stage, multi=True)
    with pytest.raises(ValueError):
        TPEDeliveryPreparationStopRecorder(repository, request, order, stage=stage)
    owner = MultiTPEDeliveryPreparationStopRecorder(repository, request, order, stage=stage)
    before = repository.get_run_with_order(request.runtime.run_id)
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
    files = _files(root)
    result = inspect_multi_delivery_preparation_stopped(request, order, owner.baseline, stage=stage)
    assert result["exitcode"] == (85 if crashed else 0)
    assert result["elapsed_seconds_upper_bound"] > 0
    assert not result["recovery_authorized"] and not result["settlement_performed"]
    assert _files(root) == files and repository.get_run_with_order(request.runtime.run_id) == before
    with pytest.raises(ValueError):
        inspect_delivery_preparation_stopped(request, order, owner.baseline, stage=stage)
    with pytest.raises(ValueError):
        owner.arm()
    with pytest.raises(ValueError):
        owner.record(simulated_stop())
    stop = root / f"tpe-delivery-{stage}-exit.json"
    stop.write_text("{}")
    with pytest.raises(ValueError):
        inspect_multi_delivery_preparation_stopped(request, order, owner.baseline, stage=stage)


@pytest.mark.parametrize("stage", ["verification", "preparation"])
def test_vector_owner_rechecks_parent_before_arm(tmp_path, stage):
    repository, order, request, root = setup(tmp_path, stage, multi=True)
    owner = MultiTPEDeliveryPreparationStopRecorder(repository, request, order, stage=stage)
    original = repository.get_run("run")
    with repository._connect() as connection:
        repository._upsert_run(connection, {**original, "diagnostic": "changed"})
    with pytest.raises(ValueError):
        owner.arm()
    assert not list(root.glob("tpe-delivery-*.json"))
