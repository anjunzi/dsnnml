"""Vector recovery-export owner probes; preparation evidence is synthetic."""

import os

import pytest

from dsnnml.service.node_runner import FunctionNodeRunner, NodeExecutionError, NodeRunnerRegistry
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.tpe_delivery_recovery import FIELD
from dsnnml.service.tpe_delivery_recovery_supervision import (
    MultiTPERecoveryExportStopRecorder,
    TPERecoveryExportStopRecorder,
    inspect_multi_recovery_export_stopped,
    inspect_recovery_export_stopped,
    load_multi_recovery_export_prepared,
)
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_delivery_preparation_supervision import setup
from tests.service.test_tpe_supervision import _crashed, _success, simulated_stop


def _prepared(tmp_path):
    repo, order, request, root = setup(tmp_path, "preparation", multi=True)
    run = repo.get_run(request.runtime.run_id)
    prepared = {**run[FIELD], "phase": "prepared"}
    with repo._connect() as connection:
        repo._upsert_run(connection, {**run, FIELD: prepared})
    return repo, order, request, root, prepared


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("crashed", [False, True])
def test_vector_recovery_export_stop_binds_original_import(tmp_path, crashed):
    repo, order, request, root, prepared = _prepared(tmp_path)
    with pytest.raises(ValueError):
        TPERecoveryExportStopRecorder(repo, request, order, prepared)
    owner = MultiTPERecoveryExportStopRecorder(repo, request, order, prepared)
    before = repo.get_run_with_order(request.runtime.run_id)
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
    assert load_multi_recovery_export_prepared(repo, request, order) == prepared
    report = inspect_multi_recovery_export_stopped(request, order, prepared)
    assert report["exitcode"] == (85 if crashed else 0)
    assert report["elapsed_seconds_upper_bound"] > 0 and not report["publication_authorized"]
    assert repo.get_run_with_order(request.runtime.run_id) == before and _files(root) == files
    for operation in (owner.arm, lambda: owner.record(simulated_stop()),
                      lambda: inspect_recovery_export_stopped(request, order, prepared)):
        with pytest.raises(ValueError):
            operation()
    (root / "tpe-recovery-export-prepared.json").write_text("{}")
    with pytest.raises(ValueError):
        load_multi_recovery_export_prepared(repo, request, order)
    with pytest.raises(ValueError):
        inspect_multi_recovery_export_stopped(request, order, prepared)


@pytest.mark.parametrize("fault", ["ancestor", "budget", "preparation"])
def test_vector_recovery_export_arm_rejects_changed_authority(tmp_path, fault):
    repo, order, request, root, prepared = _prepared(tmp_path)
    owner = MultiTPERecoveryExportStopRecorder(repo, request, order, prepared)
    changed = repo.get_run("run" if fault == "ancestor" else request.runtime.run_id)
    if fault == "ancestor":
        changed["diagnostic"] = "changed"
    else:
        changed[FIELD]["remaining_seconds" if fault == "budget" else "phase"] = 0 if fault == "budget" else "executing"
    with repo._connect() as connection:
        repo._upsert_run(connection, changed)
    with pytest.raises(ValueError):
        owner.arm()
    assert not list(root.glob("tpe-recovery-export-*.json"))
