"""Synthetic complete-update interruptions must reproduce the uninterrupted fit."""

import pytest
import torch

from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.service.cnn_execution import execute_cnn_field
from tests.service.test_cnn_resume import (
    _context,
    _data,
    _Interrupt,
    _interrupted,
    _reject_without_updates,
    _same_training,
    _store,
)


def context(path, data, **kwargs):
    return _context(path, data, parameters={"checkpoint_interval_batches": 1}, **kwargs)


@pytest.mark.parametrize("mode", ["same_run", "explicit", "global"])
@pytest.mark.parametrize("point,occurrence,batches", [
    ("cnn_batch_checkpoint_complete", 1, 1),
    ("cnn_validation_batch", 1, 3),
    ("cnn_train_batch", 2, 1),
])
def test_batch_resume_in_first_epoch_is_exact(tmp_path, mode, point, occurrence, batches):
    data = _data(tmp_path / "data.npz")
    expected = execute_cnn_field(context(tmp_path / "baseline", data))
    source = context(tmp_path / "source", data)
    payload = _interrupted(source, point=point, occurrence=occurrence)
    assert payload["completed_epoch"] == 0
    assert payload["completed_batches"] == batches
    assert payload["best_state_dict"] is None
    CheckpointIndex(tmp_path).rebuild()
    target = context(tmp_path / ("source" if mode == "same_run" else "target"), data,
                     source="source" if mode == "explicit" else "")
    result = execute_cnn_field(target)
    assert result.outputs["summary"]["resumed_from_epoch"] == 0
    assert result.outputs["summary"]["resumed_from_batch"] == batches
    assert result.outputs["summary"]["resume_source_job_id"] == "source"
    assert result.outputs["summary"]["resume_granularity"] == "completed_batch"
    _same_training(expected, result)


def test_two_retries_own_progress_and_preserve_previous_best(tmp_path):
    data = _data(tmp_path / "data.npz")
    expected = execute_cnn_field(context(tmp_path / "baseline", data))
    source = context(tmp_path / "source", data)
    payload = _interrupted(source, point="cnn_batch_checkpoint_complete", occurrence=4)
    assert payload["completed_epoch"] == 1
    retry = context(tmp_path / "retry", data, source="source")
    second = _interrupted(retry, point="cnn_batch_checkpoint_complete", occurrence=1)
    assert second["completed_epoch"] == 1 and second["completed_batches"] == 2
    _store(source).clear()
    result = execute_cnn_field(context(tmp_path / "final", data, source="retry"))
    assert result.outputs["summary"]["resumed_from_batch"] == 2
    _same_training(expected, result)


@pytest.mark.parametrize("fault", ["cursor", "permutation", "loss", "rng", "count", "adam", "best"])
@pytest.mark.parametrize("explicit", [True, False])
def test_corrupt_batch_state_is_rejected_without_contamination(tmp_path, monkeypatch, fault, explicit):
    data = _data(tmp_path / "data.npz")
    expected = execute_cnn_field(context(tmp_path / "baseline", data))
    source = context(tmp_path / "source", data)
    payload = _interrupted(source, point="cnn_batch_checkpoint_complete", occurrence=1)
    progress = payload["batch_progress"]
    if fault == "cursor":
        progress["cursor"] = 3
    elif fault == "permutation":
        progress["permutation"][0] = progress["permutation"][1]
    elif fault == "loss":
        progress["train_total"] = float("nan")
    elif fault == "rng":
        progress["permutation_rng_state"] = torch.zeros(3, dtype=torch.uint8)
    elif fault == "count":
        payload["completed_batches"] = 2
    elif fault == "adam":
        next(iter(payload["optimizer_state_dict"]["state"].values()))["step"].add_(1)
    elif fault == "best":
        payload["best_state_dict"] = payload["model_state_dict"]
    _store(source).save(payload, completed_epoch=0, completed_batches=payload["completed_batches"])
    if explicit:
        _reject_without_updates(context(tmp_path / "target", data, source="source"), monkeypatch)
        return
    result = execute_cnn_field(context(tmp_path / "source", data))
    assert result.outputs["summary"]["resumed_from_batch"] == 0
    assert result.outputs["summary"]["resume_status"] == "checkpoint_state_invalid"
    _same_training(expected, result)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA hardware")
def test_cuda_batch_resume_is_exact(tmp_path):
    data = _data(tmp_path / "data.npz")
    expected = execute_cnn_field(context(tmp_path / "baseline", data, device="cuda:0"))
    source = context(tmp_path / "source", data, device="cuda:0")
    _interrupted(source, point="cnn_batch_checkpoint_complete", occurrence=1)
    result = execute_cnn_field(context(tmp_path / "target", data, device="cuda:0", source="source"))
    assert result.outputs["summary"]["resumed_from_batch"] == 1
    _same_training(expected, result)


@pytest.mark.parametrize("interval", [2, 10])
def test_interval_and_final_batch_checkpoints(tmp_path, interval):
    data = _data(tmp_path / "data.npz")
    parameters = {"checkpoint_interval_batches": interval}
    expected = execute_cnn_field(_context(tmp_path / "baseline", data, parameters=parameters))
    source = _context(tmp_path / "source", data, parameters=parameters)
    payload = _interrupted(source, point="cnn_validation_batch", occurrence=1)
    assert payload["completed_batches"] == 3
    result = execute_cnn_field(_context(tmp_path / "target", data, source="source", parameters=parameters))
    _same_training(expected, result)


def test_final_batch_policy_checkpoint_retries_export_without_training(tmp_path):
    data = _data(tmp_path / "data.npz")
    expected = execute_cnn_field(context(tmp_path / "baseline", data))
    source = context(tmp_path / "source", data)
    payload = _interrupted(source, point="cnn_before_export", occurrence=1)
    assert payload["completed_epoch"] == 3 and payload["completed_batches"] == 0
    target = context(tmp_path / "target", data, source="source")
    target.cancellation_token = _Interrupt("cnn_train_batch", 1)
    result = execute_cnn_field(target)
    assert result.outputs["summary"]["resumed_from_epoch"] == 3
    _same_training(expected, result)


@pytest.mark.parametrize("explicit", [True, False])
def test_epoch_policy_remains_default_and_not_reused_by_batch_policy(tmp_path, monkeypatch, explicit):
    data = _data(tmp_path / "data.npz")
    source = _context(tmp_path / "source", data)
    _interrupted(source)
    if explicit:
        _reject_without_updates(context(tmp_path / "target", data, source="source"), monkeypatch)
        return
    result = execute_cnn_field(context(tmp_path / "target", data))
    assert result.outputs["summary"]["resume_status"] == "checkpoint_training_fingerprint_mismatch"
    assert result.outputs["summary"]["resumed_from_batch"] == 0


def test_api_restart_retry_imports_first_epoch_batch_into_worker(tmp_path):
    import json
    from pathlib import Path

    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from tests.service.ordinary_failure_boundary import runner
    from tests.service.test_cnn_api import _dataset, _request, _wait
    from tests.service.test_cnn_resume_api import _submit

    data = tmp_path / "data.npz"
    _dataset(data)
    request = _request(data)
    request["recipe_snapshot"]["nodes"][0]["parameters"]["checkpoint_interval_batches"] = 1
    jobs = tmp_path / "jobs"
    # The same pointer boundary runs inside a genuinely supervised node. An
    # inline failure has no durable stop proof and must not authorize retry.
    with TestClient(create_app(jobs_dir=jobs, runner=runner("batch"))) as client:
        source_id = _submit(client, request)
        source = _wait(client, source_id)
        assert source["status"] == "failed", source
        assert "batch pointer outage" in source["error"]
        assert client.get(f"/jobs/{source_id}/model").status_code == 409
    manifest_path = next((jobs / source_id / "checkpoints/in_progress").glob("*-resume.json"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["completed_epoch"] == 0 and manifest["completed_batches"] == 1
    preserved = {p: p.read_bytes() for p in manifest_path.parent.iterdir() if p.is_file()}
    with TestClient(create_app(jobs_dir=jobs)) as client:
        preview = client.post(f"/jobs/{source_id}/retry/validate", json={})
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert "ordinary_recorded_processes_stopped" in preview.json()["checked"]
        response = client.post(f"/jobs/{source_id}/retry", json={})
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]
        status = _wait(client, job_id)
        assert status["status"] == "succeeded", status
        assert status["summary"]["resumed_from_batch"] == 1
        assert status["summary"]["resumed_from_epoch"] == 0
        assert status["summary"]["resume_source_job_id"] == source_id
        stages = client.get(f"/jobs/{job_id}/stages").json()
        assert stages[0]["execution_runtime"]["executor"] == "node_process"
        card = client.get(f"/jobs/{job_id}/card").json()
        assert card["training"]["resume_granularity"] == "completed_batch"
        assert card["job_id"] == job_id
        assert client.get(f"/jobs/{job_id}/model").status_code == 200
    # Success is durably committed before best-effort checkpoint maintenance.
    # The lifespan joins the worker; observing success alone is not that barrier.
    assert not list((jobs / job_id / "checkpoints/in_progress").glob("*-resume.json"))
    assert Path(manifest_path).is_file()
    assert preserved == {p: p.read_bytes() for p in preserved}


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_independent_process_hard_exit_recovery_and_http(tmp_path, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA hardware")
    from scripts.verify_cnn_batch_recovery import verify

    report = verify(tmp_path / "evidence", device)
    assert report["status"] == "succeeded", report
    assert report["hard_exit_recovery"]["weights_history_onnx_equal"] is True
    assert report["http"]["executor"] == "node_process"
    assert report["production_approved"] is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA hardware")
def test_cuda_batch_backend_flags_are_scoped_and_restored(tmp_path):
    data = _data(tmp_path / "data.npz")
    with torch.backends.cudnn.flags(enabled=True, benchmark=True, deterministic=False):
        source = context(tmp_path / "source", data, device="cuda:0")
        _interrupted(source, point="cnn_batch_checkpoint_complete", occurrence=1)
        assert torch.backends.cudnn.benchmark is True
        assert torch.backends.cudnn.deterministic is False
