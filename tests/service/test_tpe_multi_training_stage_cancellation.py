"""Vector stage-gap cancellation proves existing work, never an unstarted worker."""

import os
from functools import partial

import pytest

from dsnnml.service import tpe_multi_root_dispatch as dispatch
from dsnnml.service import tpe_retry_preparation_supervision as preparation
from dsnnml.service import tpe_stage_cancellation as cancellation
from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionRequest
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_failure_completion import close_multi_root_training_failure
from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order
from dsnnml.service.tpe_retry_reservation import FIELD
from dsnnml.service.tpe_retry_supervision import MultiTPERetryStopRecorder
from dsnnml.service.tpe_root_dispatch import _execute
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_retry_import_cpu import _import
from tests.service.test_tpe_multi_retry_plan import _stop
from tests.service.test_tpe_multi_retry_registration import _status
from tests.service.test_tpe_multi_retry_verification_cpu import _verify
from tests.service.test_tpe_multi_root_dispatch import setup
from tests.service.test_tpe_retry_registration import child


@pytest.mark.parametrize("delivery", [False, True])
def test_training_gap_selector_uses_read_only_repository_contract(monkeypatch, delivery):
    class Reader:
        def get_run_with_order(self, key):
            assert key == "child"
            return {"run": {"tpe_delivery_recovery": {}} if delivery else {}}

    calls = []

    def inspect(*args, **kwargs):
        calls.append(kwargs)
        return "inspected"

    monkeypatch.setattr(cancellation, "inspect_multi_stage_cancellation", inspect)
    if delivery:
        with pytest.raises(ValueError, match="training-only"):
            cancellation.inspect_multi_training_stage_cancellation(Reader(), None, "child", stage="preimport")
        assert not calls
    else:
        assert cancellation.inspect_multi_training_stage_cancellation(
            Reader(), None, "child", stage="preimport") == "inspected"
        assert len(calls) == 1


@pytest.mark.parametrize("stage", ["preexport", "prepublication", "postpublication", "", None])
def test_vector_stage_gap_rejects_unsupported_modes_before_repository_access(stage):
    with pytest.raises(ValueError):
        cancellation.inspect_multi_training_stage_cancellation(None, None, None, stage=stage)
    with pytest.raises(ValueError):
        cancellation.close_multi_training_stage_cancellation(None, None, None, stage=stage, reason="cancel")


@pytest.mark.parametrize("closed", [None, 0, 1, "false"])
def test_vector_stage_gap_requires_explicit_lifecycle_boolean(closed):
    with pytest.raises(ValueError):
        cancellation.inspect_multi_training_stage_cancellation(None, None, None, stage="preimport", closed=closed)


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("stage", ["preimport", "pretraining"])
def test_actual_vector_preparation_gap_cancels_without_next_stage_or_refund(tmp_path, monkeypatch, stage):
    repo, root = setup(tmp_path)
    monkeypatch.setattr(dispatch, "_search_worker", partial(_stop, completed=False))
    with pytest.raises(NodeExecutionError):
        dispatch.execute_multi_root_delivery(repo, tmp_path, "run")
    close_multi_root_training_failure(repo, tmp_path, "run", error="owned root first epoch stop")
    source, source_files = repo.get_run_with_order("run"), _files(root)
    proposal = child(source, "stage-cancellation")
    repo.reserve_retry(source=source, initial_run=proposal)
    target = tmp_path / proposal["job_id"]
    _status(repo, target, proposal, "running")
    order = source["order"]
    context = prepare_multi_tpe_order(order, target, target.name)["context"]
    request = NodeExecutionRequest(f"{target.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    _forbid_writes(monkeypatch)
    verifier = preparation.MultiTPERetryVerificationStopRecorder(repo, request, order)
    _execute(request, partial(_verify, crashed=False), verifier, 30., None)
    seal, _ = preparation.seal_multi_retry_verification_success(repo, request, order, verifier.baseline)
    if stage == "pretraining":
        importer = preparation.MultiTPERetryPreparationStopRecorder(repo, request, order, stage="preparation")
        _execute(request, partial(_import, fault=None), importer, seal["report"]["remaining_seconds"], None)
        seal, _ = preparation.seal_multi_retry_import_success(repo, request, order, importer.baseline)
        next_owner = MultiTPERetryStopRecorder(repo, request, order, repo.get_run(target.name)[FIELD])
        unexpected = target / "tpe-retry-supervision-start.json"
    else:
        next_owner = preparation.MultiTPERetryPreparationStopRecorder(repo, request, order, stage="preparation")
        unexpected = target / "tpe-retry-preparation-start.json"
    before = repo.get_run_with_order(target.name)
    reader = ReadOnlyRunRepository(repo.db_path)
    scalar = cancellation.inspect_pretraining_cancellation if stage == "pretraining" else cancellation.inspect_preimport_cancellation
    with pytest.raises(ValueError):
        scalar(reader, tmp_path, target.name)
    unexpected.write_text("{}")
    with pytest.raises(ValueError):
        cancellation.inspect_multi_training_stage_cancellation(reader, tmp_path, target.name, stage=stage)
    unexpected.unlink()
    proof = cancellation.inspect_multi_training_stage_cancellation(reader, tmp_path, target.name, stage=stage)
    assert proof["charged_seconds"] == seal["report"]["charged_seconds"]
    assert proof["reserved_epochs"] == 3 and not proof["next_stage_started"]
    assert not proof["recovery_authorized"]
    final, reused = cancellation.close_multi_training_stage_cancellation(repo, tmp_path, target.name, stage=stage, reason="stop at proved gap")
    assert not reused and final["status"] == "canceled"
    assert {k: v for k, v in final.items() if k.startswith("tpe_")} == {
        k: v for k, v in before["run"].items() if k.startswith("tpe_")}
    closed = cancellation.inspect_multi_training_stage_cancellation(reader, tmp_path, target.name, stage=stage, closed=True)
    assert closed["bill_sha256"] == proof["bill_sha256"] and closed["charged_seconds"] == proof["charged_seconds"]
    files = _files(target)
    assert cancellation.close_multi_training_stage_cancellation(repo, tmp_path, target.name, stage=stage, reason="stop at proved gap") == (final, True)
    with pytest.raises(ValueError):
        next_owner.arm()
    canceled = repo.get_run_with_order(target.name)
    with pytest.raises(ValueError):
        repo.reserve_retry(source=canceled, initial_run=child(canceled, "forbidden"))
    assert _files(target) == files and not list(target.rglob("*.onnx"))
    if stage == "preimport":
        assert not (target / "tpe").exists()
    receipt = target / "tpe-retry-verification-exit.json"
    receipt.write_bytes(receipt.read_bytes() + b" ")
    changed = _files(target)
    with pytest.raises(ValueError):
        cancellation.inspect_multi_training_stage_cancellation(reader, tmp_path, target.name, stage=stage, closed=True)
    assert repo.get_run(target.name) == final and _files(target) == changed
    assert _files(root) == source_files and repo.get_run_with_order("run") == source
