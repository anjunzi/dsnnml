"""Repetition planning, selection and minimal CPU delivery/recovery."""

import copy
import json

import pytest

from dsnnml.domain.cnn_search import plan_cnn_search
from dsnnml.service.cnn_search_selection import select_cnn_search


def parameters(count=2):
    return {"epochs": 1, "seed": 42, "hpo": {
        "search_space": {"lr": [0.001, 0.003]}, "max_trials": count,
        "timeout_seconds": 120, "seed": 9, "repetitions": {
            "training_seeds": [3, 7], "aggregation": "mean",
            "delivery_seed": 7, "max_evaluations": 4}}}


def records(params, losses):
    return [{"trial": i + 1, "parameters": p, "best_epoch": 1, "best_val_loss": loss}
            for i, (p, loss) in enumerate(zip(plan_cnn_search(params), losses))]


def test_plan_expands_each_candidate_with_ordered_distinct_training_seeds():
    params = parameters()
    original = copy.deepcopy(params)
    plan = plan_cnn_search(params)
    assert [p["seed"] for p in plan] == [3, 7, 3, 7]
    assert plan[0]["lr"] == plan[1]["lr"] != plan[2]["lr"] == plan[3]["lr"]
    assert params == original and plan == plan_cnn_search(params)
    assert all("hpo" not in p for p in plan)


@pytest.mark.parametrize("change", [
    {"training_seeds": [1, 1]}, {"training_seeds": []}, {"training_seeds": [True]},
    {"training_seeds": [-1]}, {"training_seeds": [2**32]},
    {"delivery_seed": 10}, {"delivery_seed": True}, {"aggregation": "best"},
    {"max_evaluations": 3}, {"max_evaluations": True}, {"extra": 1},
])
def test_bad_repetition_contract_rejected(change):
    params = parameters()
    params["hpo"]["repetitions"].update(change)
    with pytest.raises(ValueError):
        plan_cnn_search(params)


def test_epoch_budget_counts_every_seed():
    params = parameters()
    params["epochs"] = 65  # 2 candidates fit, but 2*2 seeds exceed 256.
    with pytest.raises(ValueError, match="including seeds"):
        plan_cnn_search(params)


def test_mean_selects_group_but_delivery_is_predeclared_not_best_seed():
    params = parameters()
    selected, report = select_cnn_search(params, records(params, [0., 10., 6., 6.]))
    assert selected == 1  # Candidate 1 wins mean=5; deliver worse seed 7, loss=10.
    assert report["selected_candidate"] == 1
    assert report["selection_value"] == 5
    assert report["candidate_groups"][0]["validation_losses"] == [0, 10]
    assert report["candidate_groups"][0]["population_std_validation_loss"] == 5
    params["hpo"]["repetitions"]["aggregation"] = "worst"
    selected, report = select_cnn_search(params, records(params, [0., 10., 6., 6.]))
    assert selected == 3 and report["selected_candidate"] == 2


@pytest.mark.parametrize("change", ["missing", "seed", "loss", "order"])
def test_selection_rejects_missing_or_mismatched_seed_evidence(change):
    params = parameters()
    rows = records(params, [1., 2., 3., 4.])
    if change == "missing":
        rows.pop()
    elif change == "seed":
        rows[1]["parameters"]["seed"] = 3
    elif change == "loss":
        rows[1]["best_val_loss"] = float("nan")
    else:
        rows.reverse()
    with pytest.raises(ValueError):
        select_cnn_search(params, rows)


def test_minimal_cpu_http_two_seeds_and_predeclared_delivery(tmp_path):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from tests.service.test_cnn_api import _dataset, _request, _wait

    data = tmp_path / "data.npz"
    _dataset(data)
    request = _request(data)
    request["recipe_snapshot"]["nodes"][0]["parameters"].update(parameters(1))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        submitted = client.post("/production-orders", json=request)
        assert submitted.status_code == 202, submitted.text
        job = submitted.json()["job_id"]
        status = _wait(client, job)
        assert status["status"] == "succeeded", status
        report = status["summary"]["hpo"]
        assert len(report["trials"]) == 2
        assert report["selected_trial"] == 2 and report["delivery_seed"] == 7
        assert report["test_used_for_selection"] is False
        assert report["candidate_groups"][0]["training_seeds"] == [3, 7]
        assert status["summary"]["search_budget"]["reserved_epochs"] == 2
        card = client.get(f"/jobs/{job}/card").json()
        assert card["training"]["seed"] == 7
        assert card["training"]["best_val_loss"] == report["trials"][1]["best_val_loss"]
        assert client.get(f"/jobs/{job}/model").status_code == 200
        assert client.get(f"/jobs/{job}/stages").json()[0]["execution_runtime"]["executor"] == "node_process"


def test_completed_seed_retry_only_trains_missing_seed(tmp_path, monkeypatch):
    import torch

    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.cnn_execution import execute_cnn_field
    from tests.service.test_cnn_resume import _context, _data, _Interrupt

    data = _data(tmp_path / "data.npz")
    first = _context(tmp_path / "first", data, parameters=parameters(1))
    first.cancellation_token = _Interrupt("hpo_after_trial", 1)
    with pytest.raises(CancellationRequested):
        execute_cnn_field(first)
    source = next((tmp_path / "first/hpo").glob("*/search-state.json"))
    before = source.read_bytes()
    steps = []
    original = torch.optim.Adam.step
    def step(self, *args, **kwargs):
        steps.append(1)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(torch.optim.Adam, "step", step)
    second = _context(tmp_path / "second", data, source="first", parameters=parameters(1))
    result = execute_cnn_field(second)
    summary = result.outputs["summary"]
    assert len(steps) == 3  # nine samples, batch four, ONE epoch of missing seed.
    assert summary["resumed_trials"] == 1
    assert summary["search_budget"]["reserved_epochs"] == 2
    assert summary["hpo"]["selected_trial"] == 2
    assert source.read_bytes() == before
    state = json.loads(next((tmp_path / "second/hpo").glob("*/search-state.json")).read_text(encoding="utf-8"))
    assert [r["parameters"]["seed"] for r in state["trials"]] == [3, 7]
    assert "seeded_hpo.py" in state["search_identity"]["implementation"]


@pytest.mark.parametrize("change", [{"delivery_seed": 8}, {"max_evaluations": 1}, {"training_seeds": [3, 3]}])
def test_invalid_http_repetitions_create_no_job(tmp_path, change):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from tests.service.test_cnn_api import _request

    request = _request(tmp_path / "not-read.npz")
    params = parameters(1)
    params["hpo"]["repetitions"].update(change)
    request["recipe_snapshot"]["nodes"][0]["parameters"].update(params)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        assert client.post("/production-orders", json=request).status_code == 422
        assert client.get("/jobs").json()["jobs"] == []


def test_catalog_repetition_fields_have_specific_chinese_explanations():
    from dsnnml.domain.component_registry import component_catalog

    cnn = next(item.to_dict() for item in component_catalog() if item.component == "CNNFieldEncoder")
    schema = cnn["parameter_schema"]["properties"]["hpo"]["properties"]["repetitions"]
    assert set(schema["required"]) == set(parameters()["hpo"]["repetitions"])
    for name, field in schema["properties"].items():
        assert field["description_zh"] != "参数 " + name + " 的配置值。"


def test_multicandidate_http_restart_retry_preserves_groups_budget_and_sources(tmp_path_factory, monkeypatch):
    http_restart_retry_case(tmp_path_factory, monkeypatch, parameters(2))


def http_restart_retry_case(tmp_path_factory, monkeypatch, search_parameters):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from dsnnml.service.order_repository import ProductionOrderRepository
    from tests.service.test_cnn_api import _dataset, _request, _wait

    root = tmp_path_factory.mktemp("seedretry")
    data = root / "data.npz"
    _dataset(data)
    body = _request(data)
    body["recipe_snapshot"]["nodes"][0]["parameters"].update(search_parameters)
    original = ProductionOrderRepository.upsert_run
    failed = []
    def fail_once(repository, info):
        if info["status"] == "succeeded" and not failed:
            failed.append(True)
            raise OSError("injected repeated-seed final Run commit failure")
        return original(repository, info)
    monkeypatch.setattr(ProductionOrderRepository, "upsert_run", fail_once)
    with TestClient(create_app(jobs_dir=root / "jobs")) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        first = response.json()["job_id"]
        assert _wait(client, first)["status"] == "failed"
        assert failed
        assert client.get(f"/jobs/{first}/model").status_code == 409
    source = root / "jobs" / first
    journal = next((source / "hpo").glob("*/search-state.json"))
    before = journal.read_bytes()
    original_model = (source / "onnx/blackbox_step.onnx").read_bytes()
    first_card = json.loads((source / "card.json").read_text(encoding="utf-8"))
    first_report = first_card["training"]["hpo"]
    assert len(first_report["candidate_groups"]) == 2
    multi = search_parameters["hpo"].get("multi_objective")
    expected = min(first_report["candidate_groups"], key=lambda row: (
        tuple(row["objective_values"][name] for name in multi["selection"]["priority"])
        if multi else (row["selection_value"],)))
    assert first_report["selected_candidate"] == expected["candidate"]
    assert first_report["selected_trial"] == expected["trial_numbers"][1]
    # Separate app instance reloads durable order/Run records; no in-memory manager reuse.
    with TestClient(create_app(jobs_dir=root / "jobs")) as client:
        response = client.post(f"/jobs/{first}/retry", json={"reason": "resume repeated seed delivery"})
        assert response.status_code == 202, response.text
        second = response.json()["job_id"]
        status = _wait(client, second)
        assert status["status"] == "succeeded", status
        summary = status["summary"]
        assert summary["resumed_trials"] == 4
        assert summary["resume_source_job_id"] == first
        assert summary["search_budget"]["reserved_epochs"] == 4
        assert summary["search_budget"]["prior_elapsed_seconds"] == json.loads(before)["elapsed_seconds_total"]
        assert summary["hpo"] == first_report
        download = client.get(f"/jobs/{second}/model")
        assert download.status_code == 200
        assert download.content == original_model
        card = client.get(f"/jobs/{second}/card").json()
        assert card["job_id"] == second and card["training"]["seed"] == 7
        assert client.get(f"/jobs/{second}/stages").json()[0]["execution_runtime"]["executor"] == "node_process"
    assert journal.read_bytes() == before
    assert json.loads((source / "card.json").read_text(encoding="utf-8")) == first_card
    events = [json.loads(line) for line in (root / "jobs" / second / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sum(event["event"] == "hpo_trial_reused" for event in events) == 4


def test_retry_cannot_change_seed_plan_or_selection_contract(tmp_path, monkeypatch):
    import torch

    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.cnn_execution import execute_cnn_field
    from tests.service.test_cnn_resume import _context, _data, _Interrupt

    data = _data(tmp_path / "data.npz")
    first = _context(tmp_path / "first", data, parameters=parameters(1))
    first.cancellation_token = _Interrupt("hpo_after_trial", 1)
    with pytest.raises(CancellationRequested):
        execute_cnn_field(first)
    source = next((tmp_path / "first/hpo").glob("*/search-state.json"))
    before = source.read_bytes()
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **kw: pytest.fail("changed search retrained"))
    for index, change in enumerate([
        {"training_seeds": [7, 3]}, {"aggregation": "worst"},
        {"delivery_seed": 3}, {"max_evaluations": 3},
    ]):
        params = parameters(1)
        params["hpo"]["repetitions"].update(change)
        retry = _context(tmp_path / f"retry{index}", data, source="first", parameters=params)
        with pytest.raises(ValueError, match="identity mismatch"):
            execute_cnn_field(retry)
        assert not (tmp_path / f"retry{index}" / "card.json").exists()
    assert source.read_bytes() == before


def test_multiseed_selection_does_not_use_test_labels(tmp_path):
    import numpy as np

    from dsnnml.service.cnn_execution import execute_cnn_field
    from tests.service.test_cnn_resume import _context, _data

    data = _data(tmp_path / "data.npz")
    before = execute_cnn_field(_context(tmp_path / "before", data, parameters=parameters(2)))
    with np.load(data) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["test_targets"] += 10000
    np.savez_compressed(data, **arrays)
    after = execute_cnn_field(_context(tmp_path / "after", data, parameters=parameters(2)))
    assert before.outputs["summary"]["hpo"] == after.outputs["summary"]["hpo"]
    assert before.metrics != after.metrics
