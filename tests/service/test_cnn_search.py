import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.domain.cnn_search import plan_cnn_search
from dsnnml.service.cnn_execution import execute_cnn_field
from tests.service.test_cnn_resume import _context, _data, _Interrupt


def spec():
    return {"search_space": {"lr": [0.001, 0.003]}, "max_trials": 2, "timeout_seconds": 120, "seed": 9}


def context(path, data):
    return _context(path, data, parameters={"epochs": 2, "hpo": spec()})


def test_search_evaluates_test_and_exports_only_selected_candidate(tmp_path, monkeypatch):
    data = _data(tmp_path / "data.npz")
    original = torch.onnx.export
    exported = []

    def count(*args, **kwargs):
        exported.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch.onnx, "export", count)
    result = execute_cnn_field(context(tmp_path / "run", data))
    assert len(exported) == 1
    summary = result.outputs["summary"]
    report = summary["hpo"]
    assert len(report["trials"]) == 2
    best = min(report["trials"], key=lambda row: row["best_val_loss"])
    assert report["selected_trial"] == best["trial"]
    assert report["test_used_for_selection"] is False
    assert summary["resume_supported"] is False
    card = json.loads(Path(result.artifacts["base_card"]).read_text(encoding="utf-8"))
    assert card["training"]["lr"] == best["parameters"]["lr"]
    assert card["training"]["best_val_loss"] == best["best_val_loss"]
    assert card["job_id"] == "run"
    assert (tmp_path / "run/onnx/blackbox_step.onnx").is_file()
    assert len(list((tmp_path / "run/hpo").glob("*/trial-*/onnx/*.onnx"))) == 1
    journal_path = next((tmp_path / "run/hpo").glob("*/search-state.json"))
    journal = json.loads(journal_path.read_text(encoding="utf-8"))
    assert journal["phase"] == "completed" and len(journal["trials"]) == 2
    assert journal["selected_trial"] == report["selected_trial"]
    assert journal["search_resume_supported"] is False
    for row in journal["trials"]:
        pointer = row["checkpoint_pointer"]
        assert pointer["checkpoint_bytes_revalidated"] is False
        assert (journal_path.parent / pointer["path"]).is_file()
    events = [json.loads(line) for line in (tmp_path / "run/events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [event["event"] for event in events] == ["hpo_start", "hpo_trial_completed", "hpo_trial_completed", "hpo_completed"]


def test_test_labels_cannot_change_search_selection(tmp_path):
    data = _data(tmp_path / "data.npz")
    before = execute_cnn_field(context(tmp_path / "before", data))
    with np.load(data) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["test_targets"] += 10000
    np.savez_compressed(data, **arrays)
    after = execute_cnn_field(context(tmp_path / "after", data))
    assert before.outputs["summary"]["hpo"] == after.outputs["summary"]["hpo"]
    assert before.metrics != after.metrics


@pytest.mark.parametrize("point", ["hpo_before_trial", "hpo_after_trial", "hpo_before_selected_delivery", "hpo_before_publish"])
def test_search_cancellation_never_publishes_root_model(tmp_path, point):
    data = _data(tmp_path / "data.npz")
    ctx = context(tmp_path / "run", data)
    ctx.cancellation_token = _Interrupt(point, 1)
    with pytest.raises(CancellationRequested):
        execute_cnn_field(ctx)
    assert not (tmp_path / "run/onnx/blackbox_step.onnx").exists()
    assert not (tmp_path / "run/card.json").exists()
    journal = json.loads(next((tmp_path / "run/hpo").glob("*/search-state.json")).read_text(encoding="utf-8"))
    assert journal["phase"] == "canceled"
    assert journal["error"]["type"] == "CancellationRequested"
    if point == "hpo_after_trial":
        assert len(journal["trials"]) == 1


def test_deadline_fails_without_model(tmp_path, monkeypatch):
    from dsnnml.service import cnn_search_execution

    data = _data(tmp_path / "data.npz")
    clock = iter([0, 200])
    monkeypatch.setattr(cnn_search_execution.time, "monotonic", lambda: next(clock))
    with pytest.raises(TimeoutError, match="budget exceeded"):
        execute_cnn_field(context(tmp_path / "run", data))
    assert not (tmp_path / "run/card.json").exists()


@pytest.mark.parametrize("change", [
    {"max_trials": True}, {"max_trials": 17}, {"max_trials": 3}, {"timeout_seconds": 0},
    {"seed": -1}, {"extra": True}, {"search_space": {"epochs": [2, 3]}},
    {"search_space": {"lr": [0, 0.1]}}, {"search_space": {"lr": [0.1, 0.1]}},
    {"search_space": {"channels": [[0], [4]]}}, {"search_space": {"kernel_size": [2, 3]}},
])
def test_invalid_search_is_rejected(change):
    raw = spec()
    raw.update(change)
    with pytest.raises(ValueError):
        plan_cnn_search({"hpo": raw})


def test_plan_is_deterministic_unique_and_does_not_modify_input():
    parameters = {"epochs": 2, "hpo": spec()}
    before = copy.deepcopy(parameters)
    first = plan_cnn_search(parameters)
    assert first == plan_cnn_search(parameters)
    assert first[0] != first[1]
    assert parameters == before


def test_hpo_public_api_uses_isolated_worker(tmp_path):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from tests.service.test_cnn_api import _dataset, _request, _wait

    data = tmp_path / "data.npz"
    _dataset(data)
    request = _request(data)
    request["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"] = spec()
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        submitted = client.post("/production-orders", json=request)
        assert submitted.status_code == 202, submitted.text
        job = submitted.json()["job_id"]
        status = _wait(client, job)
        assert status["status"] == "succeeded", status
        assert len(status["summary"]["hpo"]["trials"]) == 2
        assert client.get(f"/jobs/{job}/model").status_code == 200
        assert client.get(f"/jobs/{job}/card").json()["training"]["resume_supported"] is False
        assert client.get(f"/jobs/{job}/stages").json()[0]["execution_runtime"]["executor"] == "node_process"


def test_selected_checkpoint_loss_never_retrains_or_exports(tmp_path, monkeypatch):
    from dsnnml.training.resume_checkpoint import RunCheckpointStore

    data = _data(tmp_path / "data.npz")
    original = RunCheckpointStore.load
    monkeypatch.setattr(RunCheckpointStore, "load", lambda self, source: (None, "manifest_not_found"))
    exports = []
    monkeypatch.setattr(torch.onnx, "export", lambda *args, **kwargs: exports.append(True))
    with pytest.raises(ValueError, match="retraining is forbidden"):
        execute_cnn_field(context(tmp_path / "run", data))
    assert exports == []
    assert not (tmp_path / "run/card.json").exists()
    monkeypatch.setattr(RunCheckpointStore, "load", original)


def test_invalid_hpo_request_creates_no_job(tmp_path):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from tests.service.test_cnn_api import _request

    request = _request(tmp_path / "not-read.npz")
    request["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"] = {**spec(), "max_trials": 100}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        assert client.post("/production-orders", json=request).status_code == 422
        assert client.get("/jobs").json()["jobs"] == []


def test_search_epoch_budget_and_product_are_bounded():
    with pytest.raises(ValueError, match="training budget"):
        plan_cnn_search({"epochs": 200, "hpo": spec()})
    with pytest.raises(ValueError, match="candidate product"):
        plan_cnn_search({"hpo": {**spec(), "search_space": {
            "lr": [i / 100 for i in range(1, 17)], "batch_size": list(range(1, 17)), "channels": [[2], [4]],
        }}})


def test_capability_exposes_nested_search_schema():
    from dsnnml.domain.component_registry import component_catalog

    cnn = next(item.to_dict() for item in component_catalog() if item.component == "CNNFieldEncoder")
    schema = cnn["parameter_schema"]["properties"]["hpo"]
    assert schema["type"] == "object" and schema["additionalProperties"] is False
    assert set(schema["required"]) == set(spec())
    assert schema["properties"]["max_trials"]["maximum"] == 16
