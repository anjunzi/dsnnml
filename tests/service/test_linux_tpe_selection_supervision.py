"""Original selection guardian survives owner death; exact cost, no recovery permit."""
import json
import multiprocessing
import sys
from pathlib import Path

import pytest

from tests.service.test_linux_tpe_owner_exit import _await, _wait

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux selection supervision")


def _selection_pause(context):
    import torch

    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.tpe_delivery_reservation import reserve_tpe_delivery

    def forbidden(*args, **kwargs):
        raise AssertionError("selection must not train or export")

    torch.optim.Adam.step = torch.optim.SGD.step = torch.onnx.export = forbidden

    class Pause:
        def raise_if_requested(self, point):
            if point == "tpe_delivery_verification_budget":
                _wait(context)  # The real verifying claim exists; no result yet.

    root = context.runtime.local_workspace()
    return reserve_tpe_delivery(ProductionOrderRepository(root.parent), root.parent, root.name,
                                cancellation_token=Pause())


def _selection_owner(directory, kind):
    from dsnnml.service import tpe_root_dispatch as dispatch
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
    from dsnnml.service.tpe_order_contract import prepare_tpe_order
    from dsnnml.service.tpe_selection_supervision import TPESelectionStopRecorder
    from dsnnml.service.tpe_supervision import TPERegisteredRootStopRecorder
    from dsnnml.service.tpe_training_dispatch import execute_training_retry
    from tests.service.test_linux_tpe_lifecycle import _queued_child
    from tests.service.test_tpe_root_dispatch import _setup
    from tests.service.test_tpe_supervision import _partial_tpe_failure

    jobs = Path(directory)
    repo, root = _setup(jobs, timeout_seconds=300)
    if kind == "child":
        dispatch._search_worker = _partial_tpe_failure
        assert execute_tpe_lifecycle(repo, jobs, root.name)["status"] == "failed"
        root = _queued_child(repo, jobs, root.name, "selection-supervision")
        execute_training_retry(repo, jobs, root.name)
    order = repo.get_run_with_order(root.name)["order"]
    context = prepare_tpe_order(order, root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    if kind == "root":
        dispatch._execute(request, dispatch._search_worker,
                          TPERegisteredRootStopRecorder(repo, request, order), 300, None)
    recorder = TPESelectionStopRecorder(repo, request, order)
    (jobs / "selection-run.json").write_text(json.dumps(root.name))
    dispatch._execute(request, _selection_pause, recorder, recorder.baseline["source"]["remaining_seconds"], None)


@pytest.mark.parametrize("kind", ["root", "child"])
def test_selection_owner_exit_settles_cost_without_recovery_authority(tmp_path, kind):
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.node_worker import NodeWorkerError
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.pod_process_identity import observe_pod_process
    from dsnnml.service.tpe_order_contract import prepare_tpe_order
    from dsnnml.service.tpe_selection_supervision import (
        inspect_selection_stopped,
        settle_interrupted_selection,
    )
    from tests.service.test_cnn_progress_inspection import _files

    owner = multiprocessing.get_context("spawn").Process(target=_selection_owner, args=(str(tmp_path), kind))
    owner.start()
    try:
        _await(lambda: (tmp_path / "selection-run.json").exists(), limit=120)
        root = tmp_path / json.loads((tmp_path / "selection-run.json").read_text())
        _await(lambda: (root / "worker-ready").exists(), limit=120)
        repo = ProductionOrderRepository(tmp_path)
        record = repo.get_run_with_order(root.name)
        order, run = record["order"], record["run"]
        context = prepare_tpe_order(order, root, root.name)["context"]
        request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
        assert run["tpe_delivery_reservation"]["phase"] == "verifying"
        with pytest.raises((ValueError, OSError)):
            inspect_selection_stopped(repo, request, order)
        owner.kill()
        owner.join(5)

        def stopped():
            for path in (root / ".linux-tpe-stages").glob("*/recorded.json"):
                if json.loads(path.read_text())["receipt_name"] == "tpe-selection-exit.json":
                    guardian = json.loads((path.parent / "binding.json").read_text())["guardian"]
                    if observe_pod_process(guardian["identity"], expected_sha256=guardian["sha256"])["status"] == "stopped":
                        return path.parent
            return None

        _await(lambda: stopped() is not None)
        stage = stopped()
        report = inspect_selection_stopped(repo, request, order)
        assert report["exitcode"] != 0 and not report["timed_out"]
        assert report["elapsed_seconds_upper_bound"] > 0
        assert report["settlement_performed"] is False and report["recovery_authorized"] is False
        original = _files(root)
        for path in [root / name for name in ("tpe-selection-baseline.json", "tpe-selection-start.json",
                                              "tpe-selection-exit.json")] + [stage / "recorded.json", stage / "stopped.json"]:
            raw = path.read_bytes()
            try:
                path.write_text("{}")
                faulty = _files(root)
                with pytest.raises((ValueError, OSError, KeyError, NodeWorkerError)):
                    inspect_selection_stopped(repo, request, order)
                assert _files(root) == faulty and repo.get_run_with_order(root.name) == record
            finally:
                path.write_bytes(raw)
        if kind == "child":
            ancestor = repo.get_run(run["source_job_id"])
            try:
                repo.upsert_run({**ancestor, "owned_test_change": True})
                with pytest.raises(ValueError):
                    inspect_selection_stopped(repo, request, order)
            finally:
                with repo._connect() as connection:
                    repo._upsert_run(connection, ancestor)
        assert inspect_selection_stopped(repo, request, order) == report
        assert _files(root) == original and repo.get_run_with_order(root.name) == record
        assert "tpe_selection_settlement" not in run and not (root / "tpe-delivery").exists()
        _check_settlement(repo, request, order, record, original, report, settle_interrupted_selection)
    finally:
        if owner.is_alive():
            owner.kill()
            owner.join(5)
        owner.close()


def _check_settlement(repo, request, order, record, original, report, settle):
    from dsnnml.service.tpe_cancellation import request_tpe_cancellation
    from dsnnml.service.tpe_selection_supervision import inspect_interrupted_selection
    from tests.service.test_cnn_progress_inspection import _files

    root = request.runtime.local_workspace()
    run = record["run"]
    field = "tpe_selection_settlement"
    # Ordinary status writers cannot mint the new owned budget field.
    repo.upsert_run({**run, field: {"charged_seconds": 0}})
    assert repo.get_run_with_order(root.name) == record
    preview = inspect_interrupted_selection(repo, request, order)
    assert preview["settlement_performed"] is False and preview["recovery_authorized"] is False
    source = json.loads((root / "tpe-selection-baseline.json").read_text())["source"]
    assert preview["charged_seconds"] - source["charged_seconds"] == pytest.approx(report["elapsed_seconds_upper_bound"])
    assert preview["remaining_seconds"] + preview["charged_seconds"] == pytest.approx(300)
    assert preview["reserved_epochs"] == source["reserved_epochs"]
    assert preview["phase"] == "interrupted" and not preview["time_budget_exhausted"]

    request_tpe_cancellation(repo, root.parent, root.name, reason="owned test cancellation")
    try:
        with pytest.raises(ValueError):
            settle(repo, request, order)
        assert repo.get_run_with_order(root.name) == record
    finally:
        (root / "cancel-request.json").unlink()

    # Later work appearing while the settlement lock is held must roll back.
    marker = root / "tpe-export-supervision-start.json"
    try:
        with pytest.raises(ValueError):
            settle(repo, request, order, _precommit_check=lambda: marker.write_text("{}"))
        assert repo.get_run_with_order(root.name) == record
    finally:
        marker.unlink(missing_ok=True)
    extra = root / ".linux-tpe-stages/unexpected-stage"
    extra.mkdir()
    try:
        with pytest.raises(ValueError):
            settle(repo, request, order)
    finally:
        extra.rmdir()
    assert _files(root) == original
    bill, reused = settle(repo, request, order)
    assert not reused and bill == {**preview, "settlement_performed": True}
    saved = {**run, field: bill}
    assert repo.get_run(root.name) == saved
    assert settle(repo, request, order) == (bill, True)
    assert inspect_interrupted_selection(repo, request, order) == bill
    repo.upsert_run({**saved, field: {**bill, "charged_seconds": 0}})
    assert repo.get_run(root.name) == saved
    try:
        with repo._connect() as connection:
            repo._upsert_run(connection, {**saved, field: {**bill, "charged_seconds": 0}})
        with pytest.raises(ValueError):
            settle(repo, request, order)
    finally:
        with repo._connect() as connection:
            repo._upsert_run(connection, saved)
    assert settle(repo, request, order) == (bill, True)
    assert _files(root) == original
    assert repo.get_run(root.name)["tpe_delivery_reservation"] == run["tpe_delivery_reservation"]
