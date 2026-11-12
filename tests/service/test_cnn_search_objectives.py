"""Objective evidence checks and tiny CPU production search."""

import copy

import pytest

from dsnnml.domain.cnn_search import plan_cnn_search
from dsnnml.domain.cnn_search_objectives import OBJECTIVES, cnn_trainable_parameter_count
from dsnnml.service.cnn_search_selection import select_cnn_search
from tests.service.test_cnn_search_repetitions import parameters


def config(repeated=False):
    params = parameters(2)
    params.update(input_variables=["x", "y"], output_variables=["a", "b"], kernel_size=3)
    params["hpo"]["search_space"] = {"channels": [[2], [4]]}
    if not repeated:
        params["hpo"].pop("repetitions")
    params["hpo"]["multi_objective"] = {"objectives": list(OBJECTIVES),
        "selection": {"strategy": "lexicographic", "priority": list(OBJECTIVES)}}
    return params


def rows(params):
    result = []
    for number, p in enumerate(plan_cnn_search(params), 1):
        count = cnn_trainable_parameter_count(p)
        result.append({"trial": number, "parameters": p, "best_epoch": 1,
                       "best_val_loss": 1. / count, "trainable_parameter_count": count})
    return result


@pytest.mark.parametrize("repeated", [False, True])
def test_pareto_tradeoff_requires_explicit_priority_and_fixed_delivery_seed(repeated):
    params = config(repeated)
    records = rows(params)
    selected, report = select_cnn_search(params, records)
    assert len(report["pareto_candidates"]) == 2
    assert records[selected]["trainable_parameter_count"] == max(r["trainable_parameter_count"] for r in records)
    params["hpo"]["multi_objective"]["selection"]["priority"].reverse()
    selected, report = select_cnn_search(params, records)
    assert records[selected]["trainable_parameter_count"] == min(r["trainable_parameter_count"] for r in records)
    if repeated:
        assert records[selected]["parameters"]["seed"] == 7
    assert report["selection_values"]["trainable_parameter_count"] == records[selected]["trainable_parameter_count"]


def test_dominated_candidate_is_not_in_front():
    params = config()
    records = rows(params)
    for row in records:
        row["best_val_loss"] = float(row["trainable_parameter_count"])
    selected, report = select_cnn_search(params, records)
    assert report["pareto_candidates"] == [selected + 1]


@pytest.mark.parametrize("value", [None, True, -1, 1.5, 1])
def test_count_evidence_cannot_be_missing_or_forged(value):
    params = config()
    records = rows(params)
    records[0]["trainable_parameter_count"] = value
    with pytest.raises(ValueError, match="parameter count"):
        select_cnn_search(params, records)


@pytest.mark.parametrize("change", [
    {"objectives": ["latency_ms", "validation_standardized_mse"]},
    {"objectives": [OBJECTIVES[0], OBJECTIVES[0]]},
    {"selection": {"strategy": "automatic", "priority": list(OBJECTIVES)}},
    {"selection": {"strategy": "lexicographic", "priority": [OBJECTIVES[0]]}},
    {"extra": True},
])
def test_unsupported_or_ambiguous_goals_are_not_silently_reinterpreted(change):
    params = config()
    params["hpo"]["multi_objective"].update(change)
    with pytest.raises(ValueError):
        plan_cnn_search(params)


@pytest.mark.parametrize("channels,kernel", [([2], 1), ([2, 4], 3), ([3], 5)])
def test_parameter_count_matches_actual_torch_tensors(channels, kernel):
    from dsnnml.models.cnn_designed import build_cnn_model

    params = config()
    params.update(channels=channels, kernel_size=kernel)
    model = build_cnn_model(params)
    assert cnn_trainable_parameter_count(params) == sum(p.numel() for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_custom_nd_count_matches_actual_tensors_without_training(dimension):
    from dsnnml.domain.cnn_architecture import validate_cnn_definition
    from dsnnml.models.cnn_designed import build_cnn_model
    from tests.domain.test_cnn_architecture import draft

    raw = draft()
    raw["architecture"]["spatial_dimension"] = dimension
    raw["architecture"]["blocks"][0]["kernel_size"] = [3] * dimension
    params = {"input_variables": ["x", "y"], "output_variables": ["z"],
              "component_definition": validate_cnn_definition(raw, require_digest=False)}
    model = build_cnn_model(params)
    assert cnn_trainable_parameter_count(params) == sum(p.numel() for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize("repeated", [False, True])
def test_cpu_http_multiobjective_reports_real_evidence_and_delivers(tmp_path, repeated):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from tests.service.test_cnn_api import _dataset, _request, _wait

    data = tmp_path / "data.npz"
    _dataset(data)
    request = _request(data)
    target = request["recipe_snapshot"]["nodes"][0]["parameters"]
    target.update(epochs=1, hpo=copy.deepcopy(config(repeated)["hpo"]))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        status = _wait(client, job)
        assert status["status"] == "succeeded", status
        report = status["summary"]["hpo"]
        assert report["schema_version"] == "1.2"
        assert report["selected_candidate"] in report["pareto_candidates"]
        assert report["test_used_for_selection"] is False
        assert len(report["trials"]) == (4 if repeated else 2)
        for row in report["trials"]:
            assert row["trainable_parameter_count"] == cnn_trainable_parameter_count(row["parameters"])
        chosen = report["trials"][report["selected_trial"] - 1]
        card = client.get(f"/jobs/{job}/card").json()
        assert card["training"]["seed"] == (7 if repeated else 42)
        assert card["training"]["best_val_loss"] == chosen["best_val_loss"]
        assert client.get(f"/jobs/{job}/model").status_code == 200


def test_unsupported_http_objective_creates_no_job(tmp_path):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from tests.service.test_cnn_api import _request

    request = _request(tmp_path / "unused.npz")
    spec = config()["hpo"]
    spec["multi_objective"]["objectives"][1] = "latency_ms"
    request["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"] = spec
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        assert client.post("/production-orders", json=request).status_code == 422
        assert client.get("/jobs").json()["jobs"] == []


def test_multiobjective_multiseed_http_restart_retry_retains_decision(tmp_path_factory, monkeypatch):
    from tests.service.test_cnn_search_repetitions import http_restart_retry_case

    params = config(True)
    params["hpo"]["multi_objective"]["selection"]["priority"].reverse()
    http_restart_retry_case(tmp_path_factory, monkeypatch, {"epochs": 1, "hpo": params["hpo"]})


def test_multiobjective_bad_recovery_evidence_or_changed_decision_never_updates(tmp_path, monkeypatch):
    import json

    import torch

    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.cnn_execution import execute_cnn_field
    from tests.service.test_cnn_resume import _context, _data, _Interrupt

    data = _data(tmp_path / "data.npz")
    params = {"epochs": 1, "hpo": config()["hpo"]}
    first = _context(tmp_path / "first", data, parameters=params)
    first.cancellation_token = _Interrupt("hpo_after_trial", 1)
    with pytest.raises(CancellationRequested):
        execute_cnn_field(first)
    source = next((tmp_path / "first/hpo").glob("*/search-state.json"))
    before = source.read_bytes()
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **kw: pytest.fail("bad objective source trained"))
    for index, invalid in enumerate([None, True, 1]):
        state = json.loads(before)
        if invalid is None:
            state["trials"][0].pop("trainable_parameter_count")
        else:
            state["trials"][0]["trainable_parameter_count"] = invalid
        source.write_text(json.dumps(state), encoding="utf-8")
        pinned = source.read_bytes()
        retry = _context(tmp_path / f"bad{index}", data, source="first", parameters=params)
        with pytest.raises(ValueError, match="parameter count evidence"):
            execute_cnn_field(retry)
        assert source.read_bytes() == pinned
        assert not (tmp_path / f"bad{index}" / "card.json").exists()
    source.write_bytes(before)
    changed = copy.deepcopy(params)
    changed["hpo"]["multi_objective"]["selection"]["priority"].reverse()
    with pytest.raises(ValueError, match="identity mismatch"):
        execute_cnn_field(_context(tmp_path / "changed", data, source="first", parameters=changed))
    assert source.read_bytes() == before
