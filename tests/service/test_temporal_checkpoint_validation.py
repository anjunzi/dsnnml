"""Read-only inspection of actual original-executor epoch/batch snapshots."""

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest
import torch

from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionError
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_field_execution import request, run, source


def completed(tmp_path, *, interval=0, monkeypatch=None):
    data = source(tmp_path)
    pod = run(request(tmp_path, data, "PODReducer")).output_artifacts["coefficients"]
    node = request(tmp_path, data, "LSTMBlackbox", pod)
    node = replace(node, runtime=replace(node.runtime, run_id=tmp_path.name, metadata={
        **node.runtime.metadata, "temporal_training_id": "synthetic-order", "s3_strict_resume": True}))
    node = replace(node, envelope=replace(node.envelope, parameters={
        **node.envelope.parameters, "checkpoint_interval_batches": interval}))
    if monkeypatch is None:
        run(node)
    else:
        original, committed = os.replace, []

        def stop(src, dst, *args, **kwargs):
            result = original(src, dst, *args, **kwargs)
            if str(dst).endswith("-resume.json") and not committed:
                committed.append(True)
                raise OSError("synthetic failure after durable progress")
            return result

        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", stop)
            with pytest.raises(NodeExecutionError, match="synthetic failure"):
                run(node)
        assert committed
    return NodeExecutionContext(component="LSTMBlackbox", node_id=node.envelope.node_id,
        stage_id=node.envelope.stage_id, inputs=node.envelope.inputs, execution_fingerprint=node.envelope.execution_fingerprint,
        envelope=node.envelope, runtime=node.runtime)


def test_complete_epoch_inspection_preserves_files_and_random_state(tmp_path):
    from dsnnml.service.temporal_checkpoint_validation import inspect_temporal_checkpoint

    context = completed(tmp_path)
    before, rng = snapshot(tmp_path), torch.get_rng_state().clone()
    report = inspect_temporal_checkpoint(context)
    assert report["recovery_authorized"] is False
    assert report["completed_epoch"] == 2 and report["completed_batches"] == 0
    assert report["run_id"] == tmp_path.name and report["training_id"] == "synthetic-order"
    assert snapshot(tmp_path) == before
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize("interval, partial", [(1, False), (1, True), (0, True)])
def test_complete_and_partial_progress_inspection_does_not_train(tmp_path, monkeypatch, interval, partial):
    from dsnnml.service.temporal_checkpoint_validation import inspect_temporal_checkpoint

    context = completed(tmp_path, interval=interval, monkeypatch=monkeypatch if partial else None)
    before, rng = snapshot(tmp_path), torch.get_rng_state().clone()
    report = inspect_temporal_checkpoint(context)
    expected_epoch = (0 if interval else 1) if partial else 2
    assert report["completed_epoch"] == expected_epoch
    assert report["completed_batches"] == (1 if interval and partial else 0)
    assert report["recovery_authorized"] is False
    assert snapshot(tmp_path) == before and torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("fault", ["model_nan", "best_nan", "optimizer_nan", "optimizer_negative", "optimizer_step",
    "rng", "sampler", "history", "normalization", "run", "order", "epoch_type"])
def test_resigned_invalid_training_state_is_rejected_read_only(tmp_path, fault):
    from dsnnml.service.temporal_checkpoint_validation import inspect_temporal_checkpoint

    context = completed(tmp_path)
    pointer = next((tmp_path / "checkpoints/in_progress").glob("*-resume.json"))
    manifest = json.loads(pointer.read_text("utf-8"))
    path = pointer.parent / manifest["checkpoint_file"]
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = payload["ordinary_state"]
    if fault in {"model_nan", "best_nan"}:
        key = "model_state_dict" if fault == "model_nan" else "best_state_dict"
        next(value for name, value in state[key].items() if "weight" in name).fill_(float("nan"))
    elif fault.startswith("optimizer"):
        adam = next(iter(state["optimizer_state_dict"]["state"].values()))
        key, value = {"optimizer_nan": ("exp_avg", float("nan")), "optimizer_negative": ("exp_avg_sq", -1.),
                      "optimizer_step": ("step", 999.)}[fault]
        adam[key].fill_(value)
    elif fault == "rng":
        state["torch_rng_state"].zero_()
    elif fault == "sampler":
        state["sampler_state"] = torch.Generator().manual_seed(123).get_state()
    elif fault == "history":
        state["history"][0]["val_loss"] = float("nan")
    elif fault == "normalization":
        next(value for name, value in state["model_state_dict"].items() if "input_mean" in name).add_(1.)
    elif fault in {"run", "order"}:
        payload["s3_temporal_checkpoint"]["run_id" if fault == "run" else "training_id"] = "foreign"
    else:
        payload["completed_epoch"] = True
    torch.save(payload, path)
    manifest.update(size_bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    pointer.write_text(json.dumps(manifest), encoding="utf-8")
    before, rng = snapshot(tmp_path), torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        inspect_temporal_checkpoint(context)
    assert snapshot(tmp_path) == before and torch.equal(rng, torch.get_rng_state())


def test_epoch_manifest_cannot_claim_a_batch_progress_field(tmp_path):
    from dsnnml.service.temporal_checkpoint_validation import inspect_temporal_checkpoint

    context = completed(tmp_path)
    path = next((tmp_path / "checkpoints/in_progress").glob("*-resume.json"))
    raw = json.loads(path.read_text("utf-8"))
    raw["completed_batches"] = 1
    path.write_text(json.dumps(raw), encoding="utf-8")
    before = snapshot(tmp_path)
    with pytest.raises(ValueError):
        inspect_temporal_checkpoint(context)
    assert snapshot(tmp_path) == before


def test_isolated_inspection_preserves_source_and_host_random_state(tmp_path):
    from dsnnml.service.temporal_checkpoint_validation import inspect_temporal_checkpoint_isolated

    context = completed(tmp_path)
    before, rng = snapshot(tmp_path), torch.get_rng_state().clone()
    report = inspect_temporal_checkpoint_isolated(context)
    assert report["completed_epoch"] == 2 and report["recovery_authorized"] is False
    assert snapshot(tmp_path) == before and torch.equal(rng, torch.get_rng_state())


def test_isolated_parent_final_read_detects_late_manifest_change(tmp_path, monkeypatch):
    from dsnnml.service import pod_projection_worker as worker
    from dsnnml.service.temporal_checkpoint_validation import inspect_temporal_checkpoint_isolated

    context = completed(tmp_path)
    pointer = next((tmp_path / "checkpoints/in_progress").glob("*-resume.json"))
    projection = context.inputs["coefficients"].local_path()
    original_run, original_open = worker.subprocess.run, Path.open
    returned, changed = [], []

    def finished(*args, **kwargs):
        result = original_run(*args, **kwargs)
        returned.append(True)
        return result

    def opened(path, *args, **kwargs):
        if returned and path == projection and not changed:
            changed.append(True)
            pointer.write_bytes(pointer.read_bytes() + b" ")
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(worker.subprocess, "run", finished)
        patch.setattr(Path, "open", opened)
        with pytest.raises(ValueError):
            inspect_temporal_checkpoint_isolated(context)
    assert changed


@pytest.mark.parametrize("fault", ["timeout", "exit", "grant", "request_digest", "epoch_boolean", "checkpoint_changed"])
def test_isolated_failure_refuses_and_releases_cpu_slot(tmp_path, monkeypatch, fault):
    from types import SimpleNamespace

    from dsnnml.service import pod_projection_worker as worker
    from dsnnml.service.temporal_checkpoint_validation import inspect_temporal_checkpoint_isolated

    context = completed(tmp_path)
    pointer = next((tmp_path / "checkpoints/in_progress").glob("*-resume.json"))
    checkpoint = pointer.parent / json.loads(pointer.read_text("utf-8"))["checkpoint_file"]
    original_bytes, original_run = checkpoint.read_bytes(), worker.subprocess.run
    before = snapshot(tmp_path)

    def failed(command, **kwargs):
        if fault == "timeout":
            raise worker.subprocess.TimeoutExpired(command, kwargs["timeout"])
        if fault == "exit":
            return SimpleNamespace(returncode=1)
        result = original_run(command, **kwargs)
        assert result.returncode == 0
        if fault == "checkpoint_changed":
            checkpoint.write_bytes(original_bytes + b"synthetic late bytes")
        else:
            report_path = Path(command[-1]) / "report.json"
            report = json.loads(report_path.read_text("utf-8"))
            key, value = {"grant": ("recovery_authorized", True), "request_digest": ("request_sha256", "0" * 64),
                          "epoch_boolean": ("completed_epoch", True)}[fault]
            report[key] = value
            report_path.write_text(json.dumps(report), encoding="utf-8")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(worker.subprocess, "run", failed)
        with pytest.raises(worker.ProjectionEvaluationError) as error:
            inspect_temporal_checkpoint_isolated(context)
    assert error.value.code == "TEMPORAL_CHECKPOINT_INSPECTION_" + ("TIMEOUT" if fault == "timeout" else "INVALID")
    if fault == "checkpoint_changed":
        checkpoint.write_bytes(original_bytes)  # Restore only this new synthetic fault fixture.
    assert snapshot(tmp_path) == before
    assert inspect_temporal_checkpoint_isolated(context)["recovery_authorized"] is False


def test_missing_progress_is_not_created_by_read_only_inspection(tmp_path):
    from dsnnml.service.temporal_checkpoint_validation import inspect_temporal_checkpoint

    context = completed(tmp_path)
    progress = tmp_path / "checkpoints/in_progress"
    progress.rename(tmp_path / "synthetic-preserved-progress")
    before = snapshot(tmp_path)
    with pytest.raises((ValueError, FileNotFoundError)):
        inspect_temporal_checkpoint(context)
    assert not progress.exists() and snapshot(tmp_path) == before


def test_reference_model_allocation_obeys_element_budget(tmp_path):
    from dsnnml.service.temporal_checkpoint_validation import inspect_temporal_checkpoint

    context = completed(tmp_path)
    context = replace(context, envelope=replace(context.envelope, parameters={
        **context.envelope.parameters, "hidden_dims": [8192]}))
    before, rng = snapshot(tmp_path), torch.get_rng_state().clone()
    with pytest.raises(ValueError, match="budget exceeded"):
        inspect_temporal_checkpoint(context)
    assert snapshot(tmp_path) == before and torch.equal(rng, torch.get_rng_state())
