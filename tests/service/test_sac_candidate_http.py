"""HTTP shape, availability and error contracts; no training or worker spawn."""

from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.domain.training_capabilities import training_capabilities
from dsnnml.service.app import create_app
from dsnnml.service.order_repository import AuthorityChangedError, OrderConflictError
from tests.service.test_sac_candidate_order import inputs  # noqa: F401


@pytest.fixture
def case(tmp_path, inputs):  # noqa: F811 -- pytest fixture injection
    parent, request, _, _ = inputs
    app = create_app(jobs_dir=tmp_path / "jobs", runner=lambda ctx: pytest.fail("must not train"))
    with TestClient(app) as client:
        manager = app.state.manager
        manager._orders.reserve(order=parent["order"], job_id="parent", request_fingerprint="fixture",
                                idempotency_key=None, initial_run={**parent["run"], "status": "pending"})
        manager._orders.upsert_run(parent["run"])
        yield client, manager, {**request, "idempotency_key": "http-key"}, parent


@pytest.mark.parametrize("fault", ["missing_key", "blank_key", "control_key", "device", "gamma", "definition", "budget_type",
                                  "step_bool", "step_negative", "step_fraction", "step_string"])
def test_malformed_body_is_422_without_reservation(case, fault):
    client, manager, body, _ = case
    body = deepcopy(body)
    if fault == "missing_key":
        body.pop("idempotency_key")
    elif fault in ("blank_key", "control_key"):
        body["idempotency_key"] = " key " if fault == "blank_key" else "a\nb"
    elif fault == "device":
        body["device"] = "cuda"
    elif fault in ("gamma", "definition"):
        body["parameters"][fault] = .9
    elif fault.startswith("step_"):
        body["parameters"]["checkpoint_interval_steps"] = {
            "step_bool": True, "step_negative": -1, "step_fraction": 1.5, "step_string": "1",
        }[fault]
    else:
        body["parameters"]["episodes"] = True
    response = client.post("/jobs/parent/sac-candidates", json=body)
    assert response.status_code == 422, response.text
    assert len(manager._orders.list_runs()) == 1


def test_unknown_parent_and_unsupported_runner(case):
    client, manager, body, _ = case
    assert client.post("/jobs/missing/sac-candidates", json=body).status_code == 404
    response = client.post("/jobs/parent/sac-candidates", json=body)
    assert response.status_code == 409 and response.json()["error"]["code"] == "SAC_CANDIDATE_NOT_AVAILABLE"
    assert len(manager._orders.list_runs()) == 1


@pytest.mark.parametrize("error,code", [(OSError, "SAC_CANDIDATE_ADMISSION_INVALID"),
    (RuntimeError, "SAC_CANDIDATE_REQUEST_FAILED"), (OrderConflictError, "ORDER_CONFLICT"),
    (AuthorityChangedError, "SAC_AUTHORITY_CHANGED")])
def test_admission_error_is_sanitized(case, monkeypatch, error, code):
    client, manager, body, _ = case
    def fail(*args, **kwargs):
        raise error("private-path-and-tensor-details")
    monkeypatch.setattr(manager, "_submit_sac_candidate", fail)
    response = client.post("/jobs/parent/sac-candidates", json=body)
    assert response.status_code == 409 and response.json()["error"]["code"] == code
    assert "private-path" not in response.text
    assert len(manager._orders.list_runs()) == 1


def test_custom_sac_capability_and_openapi(case):
    client, _, _, parent = case
    graph = ModelGraph.from_dict(parent["order"]["recipe_snapshot"])
    declaration = training_capabilities(GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph)))
    mode = next(item for item in declaration["modes"] if item["operation"] == "fine_tune")
    assert mode["status"] == "conditional" and mode["endpoint"] == "POST /jobs/{job_id}/sac-candidates"
    assert "parameters.episodes" in mode["editable_fields"] and "epochs" not in mode["editable_fields"]
    assert "gamma" in mode["frozen_fields"]
    schema = client.get("/openapi.json").json()
    submit = schema["components"]["schemas"]["SACCandidateSubmit"]
    assert "idempotency_key" in submit["required"] and submit["additionalProperties"] is False
    assert "202" in schema["paths"]["/jobs/{job_id}/sac-candidates"]["post"]["responses"]
