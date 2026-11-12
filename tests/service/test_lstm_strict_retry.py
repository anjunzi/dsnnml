"""Explicit LSTM retry must never turn a bad source into fresh training."""
import hashlib
import json

import onnx  # noqa: F401 -- native import order
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from dsnnml.training.logger import TrainingLogger
from tests.service.test_cnn_api import _wait
from tests.service.test_lstm_candidate_api import _body, _hashes
from tests.service.test_lstm_designed_chain import request as designed_request
from tests.service.test_lstm_snapshot_api import _request, _submit


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("candidate", [False, True], ids=["ordinary", "candidate"])
@pytest.mark.parametrize("fault", ["valid", "missing", "corrupt", "identity", "state",
                                   "model_nan", "model_dtype", "best_nan", "moment_nan",
                                   "negative_variance", "selection", "scheduler"])
def test_explicit_epoch_retry_requires_own_valid_source(tmp_path, monkeypatch, family, candidate, fault):
    request = (_request if family == "preset" else designed_request)(tmp_path, seed=19)
    request.update(device="cpu", initialization_policy="fresh")
    jobs = tmp_path / "jobs"
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    original_step, original_epoch = torch.optim.AdamW.step, TrainingLogger.epoch
    updates, retry_updates, lookups = [], [], []

    def bounded_step(optimizer, *args, **kwargs):
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        assert all(p.device.type == "cpu" for p in parameters)
        assert sum(p.numel() for p in parameters) <= 2000
        updates.append(1)
        assert len(updates) <= 40
        return original_step(optimizer, *args, **kwargs)

    def stop_second_epoch(logger, record):
        if record["epoch"] == 2:
            raise RuntimeError("strict retry fixture interruption")
        return original_epoch(logger, record)

    def retry_step(optimizer, *args, **kwargs):
        retry_updates.append(1)
        if fault != "valid":
            raise RuntimeError("forbidden fresh update after invalid explicit source")
        return bounded_step(optimizer, *args, **kwargs)

    def no_global_lookup(*args, **kwargs):
        lookups.append(1)
        raise RuntimeError("explicit retry must not search global epoch index")

    monkeypatch.setattr(torch.optim.AdamW, "step", bounded_step)
    with TestClient(create_app(jobs_dir=jobs, runner=runner)) as client:
        parent, parent_before = None, None
        if candidate:
            parent, _ = _submit(client, request)
            parent_before = _hashes(jobs / parent)
        with monkeypatch.context() as patch:
            patch.setattr(TrainingLogger, "epoch", stop_second_epoch)
            if candidate:
                body = _body(tmp_path)
                body.pop("assessment")
                response = client.post(f"/jobs/{parent}/candidates", json=body)
            else:
                response = client.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = _wait(client, source)
            assert failed["status"] == "failed" and "fixture interruption" in failed["error"]
        root = jobs / source / "checkpoints/in_progress"
        pointer = next(root.glob("*-resume.json"))
        manifest = json.loads(pointer.read_text(encoding="utf-8"))
        assert manifest["completed_epoch"] == 1
        generation = root / manifest["checkpoint_file"]
        if fault == "missing":
            generation.rename(generation.with_suffix(".unavailable"))
        elif fault == "corrupt":
            generation.write_bytes(b"invalid owned test fixture")
        elif fault == "identity":
            manifest["execution_fingerprint"] = "0" * 64
            pointer.write_text(json.dumps(manifest), encoding="utf-8")
        elif fault not in {"valid", "missing", "corrupt", "identity"}:
            payload = torch.load(generation, map_location="cpu", weights_only=True)
            if fault == "state":
                payload["history"] = []
            elif fault in {"model_nan", "best_nan"}:
                key = "model_state_dict" if fault == "model_nan" else "best_state_dict"
                next(value for value in payload[key].values() if value.is_floating_point()).fill_(float("nan"))
            elif fault == "model_dtype":
                state = payload["model_state_dict"]
                key = next(key for key, value in state.items() if value.is_floating_point())
                state[key] = state[key].double()
            elif fault in {"moment_nan", "negative_variance"}:
                moment = next(iter(payload["optimizer_state_dict"]["state"].values()))
                moment["exp_avg" if fault == "moment_nan" else "exp_avg_sq"].fill_(
                    float("nan") if fault == "moment_nan" else -1)
            elif fault == "selection":
                payload["patience_left"] -= 1
            elif fault == "scheduler":
                payload["scheduler_state_dict"]["T_max"] += 1
            torch.save(payload, generation)
            manifest.update(size_bytes=generation.stat().st_size,
                            sha256=hashlib.sha256(generation.read_bytes()).hexdigest())
            pointer.write_text(json.dumps(manifest), encoding="utf-8")
        source_before = _hashes(jobs / source)
        with monkeypatch.context() as patch:
            patch.setattr(torch.optim.AdamW, "step", retry_step)
            patch.setattr(CheckpointIndex, "epoch_candidates", no_global_lookup)
            response = client.post(f"/jobs/{source}/retry", json={"reason": "strict source regression"})
            assert response.status_code == 202, response.text
            result = _wait(client, response.json()["job_id"])
        client.app.state.manager.shutdown(wait=True)
        assert _hashes(jobs / source) == source_before
        if parent:
            assert _hashes(jobs / parent) == parent_before
        assert not lookups, "explicit retry searched another order's epoch progress"
        if fault == "valid":
            assert result["status"] == "succeeded", result.get("error")
            card = json.loads((jobs / result["job_id"] / "card.json").read_text("utf-8"))
            assert card["evaluation"]["metric_validity"]["per_variable"]
            assert result["summary"]["resumed_from_epoch"] == 1
            assert 0 < len(retry_updates) < 14
        else:
            assert not retry_updates, "invalid explicit source attempted fresh training"
            assert result["status"] == "failed", result
            assert "required resume rejected" in result["error"]
