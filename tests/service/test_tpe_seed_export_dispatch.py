"""Actual owned fixed-seed ONNX export, caught failure and hard process exit."""

import copy
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionRequest
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_delivery_reservation import reserve_seeded_delivery
from dsnnml.service.tpe_seed_dispatch import execute_owned_seeded_retry
from dsnnml.service.tpe_seed_export_dispatch import execute_owned_seeded_export
from dsnnml.service.tpe_seed_export_settlement import (
    settle_seeded_export,
    settle_seeded_export_interrupted,
)
from dsnnml.service.tpe_seed_export_supervision import inspect_seeded_export_stopped
from dsnnml.service.tpe_seed_preparation import prepare_seeded_retry
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from dsnnml.service.tpe_seed_settlement import DELIVERY_FIELD, EXPORT_SETTLEMENT_FIELD
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_authority import owned
from tests.service.test_tpe_seed_retry_plan import _partial_seed_worker
from tests.service.test_tpe_supervision import _crashed


def _no_training_export_worker(context):
    import torch

    from dsnnml.service.tpe_seed_export_dispatch import _seeded_export_worker

    def forbidden(*args, **kwargs):
        raise AssertionError("owned export retrained model")
    torch.optim.Adam.step = forbidden
    return _seeded_export_worker(context)


def _failed_export_worker(context):
    import torch
    def failed(*args, **kwargs):
        raise RuntimeError("owned ONNX failure")
    torch.onnx.export = failed
    return _no_training_export_worker(context)


def _crash_export_at(context, name):
    import dsnnml.service.tpe_seed_delivery_execution as execution
    publish = execution._publish
    def interrupted(path, value):
        publish(path, value)
        if path.name == name:
            os._exit(85)
    execution._publish = interrupted
    return _no_training_export_worker(context)


def _interrupted_export_worker(context):
    return _crash_export_at(context, "reservation.json")


def _uncommitted_export_worker(context):
    return _crash_export_at(context, "terminal.json")


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned CPU export")
@pytest.mark.parametrize("mode", ["success", "failed", "crashed", "interrupted", "uncommitted"])
def test_owned_export_stop_binds_reservation_not_publication(tmp_path, monkeypatch, mode):
    repository = owned(tmp_path, real=True, worker=_partial_seed_worker, max_reserved_epochs=12)
    reserve_seeded_retry(repository, tmp_path, "run", "child")
    prepare_seeded_retry(repository, tmp_path, "run", "child")
    execute_owned_seeded_retry(repository, tmp_path, "child")
    reserved = reserve_seeded_delivery(repository, tmp_path, "child")
    source = repository.get_run_with_order("run")
    files, trained = _files(tmp_path / "run"), _files(tmp_path / "child/tpe")
    context = prepare_seeded_tpe_order(source["order"], tmp_path / "child", "child")["context"]
    request = NodeExecutionRequest(f"child:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    monkeypatch.setattr("dsnnml.service.tpe_seed_export_dispatch._seeded_export_worker",
        {"success": _no_training_export_worker, "failed": _failed_export_worker, "crashed": _crashed,
         "interrupted": _interrupted_export_worker, "uncommitted": _uncommitted_export_worker}[mode])
    if mode == "success":
        result = execute_owned_seeded_export(repository, tmp_path, "child")
        assert result["result"]["terminal"]["phase"] == "exported"
        assert result["settlement_performed"] and not result["publication_performed"]
        session = ort.InferenceSession(result["result"]["artifacts"]["model"], providers=["CPUExecutionProvider"])
        with np.load(tmp_path / "data.npz", allow_pickle=False) as data:
            prediction = session.run(None, {"grids": data["test_grids"][:2].reshape(2, -1)})[0]
        assert prediction.shape == (2, 2) and np.isfinite(prediction).all()
    else:
        with pytest.raises(NodeExecutionError, match="owned ONNX failure" if mode == "failed" else None) as failure:
            execute_owned_seeded_export(repository, tmp_path, "child")
        if mode == "failed":
            assert failure.value.seeded_export_settlement["phase"] == "failed"
        else:
            assert failure.value.seeded_export_settlement["phase"] == {
                "crashed": "preclaim_stopped", "interrupted": "export_interrupted",
                "uncommitted": "commit_uncertain"}[mode]
    stopped = inspect_seeded_export_stopped(request, source["order"], reserved)
    assert stopped["exitcode"] == (0 if mode in {"success", "failed"} else 85)
    assert not stopped["timed_out"] and not stopped["publication_authorized"]
    current = repository.get_run("child")
    assert current["status"] == "running"
    assert current[DELIVERY_FIELD]["phase"] == {"success": "exported", "failed": "failed", "crashed": "reserved",
                                               "interrupted": "executing", "uncommitted": "executing"}[mode]
    if mode in {"success", "failed"}:
        assert stopped["elapsed_seconds_upper_bound"] >= current[DELIVERY_FIELD]["execution_elapsed_seconds"]
    with pytest.raises((ValueError, NodeExecutionError)):
        execute_owned_seeded_export(repository, tmp_path, "child")
    changed = copy.deepcopy(reserved)
    changed["remaining_seconds"] += 1
    with pytest.raises(ValueError):
        inspect_seeded_export_stopped(request, source["order"], changed)
    assert _files(tmp_path / "run") == files and _files(tmp_path / "child/tpe") == trained
    assert repository.get_run_with_order("run") == source
    if mode in {"crashed", "interrupted"}:
        report = settle_seeded_export_interrupted(repository, request, source["order"], reserved)
        assert report == current[EXPORT_SETTLEMENT_FIELD] and report["terminal_sha256"] is None
        assert report["execution_seconds_observed"] is None and report["artifacts"] == {}
        assert not report["publication_authorized"]
    else:
        report = settle_seeded_export(repository, request, source["order"], reserved, uncommitted=mode == "uncommitted")
        assert report == current[EXPORT_SETTLEMENT_FIELD]
        assert report["charged_seconds"] == reserved["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
        assert report["reserved_epochs"] == 9 and not report["publication_authorized"]
        if mode == "success":
            model = Path(result["result"]["artifacts"]["model"])
            model.write_bytes(model.read_bytes() + b"tampered")
            with pytest.raises(ValueError, match="artifact bytes"):
                settle_seeded_export(repository, request, source["order"], reserved)
            assert repository.get_run("child")[EXPORT_SETTLEMENT_FIELD] == report
    if mode == "uncommitted":
        assert report["terminal_phase"] == "exported" and report["phase"] == "commit_uncertain"
        with pytest.raises(ValueError, match="committed reservation"):
            settle_seeded_export(repository, request, source["order"], reserved)
        with pytest.raises(ValueError, match="absent terminal"):
            settle_seeded_export_interrupted(repository, request, source["order"], reserved)


@pytest.mark.parametrize("length", [240, 280])
@pytest.mark.parametrize("fault", [None, "bytes", "path"])
def test_long_export_artifact_recheck_preserves_pins(tmp_path, length, fault):
    """Actual file proof with synthetic artifacts, not ONNX/numerical acceptance."""
    import hashlib
    import json
    from types import SimpleNamespace

    from dsnnml._paths import io_path
    from dsnnml.service.tpe_seed_export_settlement import _inspect_export_artifacts

    root = tmp_path / ("x" * max(1, length - len(str(tmp_path)) - 1))
    selected = dict(selected_trial=1, selection_value=1., delivery_seed=7,
        selected_receipt={"record": {"best_val_loss": 2.}}, objective="validation_standardized_mse",
        tie_break="earliest_proposal", candidates=[], identity="a" * 64, journal_sha256="b" * 64)
    compiled = {"context": SimpleNamespace(cancellation_token=None), "repetitions": {"delivery_seed": 7}}
    hpo = dict(strategy="finite_tpe", repetitions=compiled["repetitions"], selected_trial=1,
        selection_value=1., delivery_seed=7, delivery_seed_validation_value=2., objective=selected["objective"],
        tie_break=selected["tie_break"], candidates=[], search_identity=selected["identity"],
        journal_sha256=selected["journal_sha256"], test_used_for_selection=False)
    paths = dict(model="seeded-tpe-delivery/trial-001/onnx/blackbox_step.onnx",
        checkpoint="seeded-tpe-delivery/trial-001/cnn/cnn_field.pt",
        report="seeded-tpe-delivery/report.json", base_card="seeded-tpe-delivery/card.json")
    artifacts = {}
    for key, relative in paths.items():
        path = io_path(root / relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps({"training": {"hpo": hpo, "best_val_loss": 2.}}).encode() if key in {
            "report", "base_card"} else b"synthetic bytes; not a numerical model"
        path.write_bytes(raw)
        artifacts[key] = {"path": relative, "sha256": hashlib.sha256(raw).hexdigest()}
    if fault == "bytes":
        io_path(root / paths["model"]).write_bytes(b"tampered")
    if fault == "path":
        artifacts["model"]["path"] = "elsewhere.onnx"
    before = _files(root)
    if fault:
        with pytest.raises(ValueError, match="artifact (bytes|path)"):
            _inspect_export_artifacts(root, compiled, selected, {"phase": "exported", "artifacts": artifacts})
    else:
        assert _inspect_export_artifacts(root, compiled, selected,
            {"phase": "exported", "artifacts": artifacts}) == artifacts
    assert _files(root) == before
