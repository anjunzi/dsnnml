"""Observe real HTTP executor dispatch without performing optimizer updates."""
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from dsnnml.training.trainer import Trainer
from tests.service.test_cnn_api import _wait
from tests.service.test_lstm_designed_chain import request as designed_request
from tests.service.test_lstm_snapshot_api import _request


@pytest.mark.parametrize("factory", [_request, designed_request], ids=["preset", "designed"])
@pytest.mark.parametrize("interval", [0, 1], ids=["epoch", "batch"])
@pytest.mark.parametrize("policy", [None, "fresh"], ids=["default", "fresh"])
def test_new_order_policy_is_unchanged_but_explicit_retry_is_strict(tmp_path, monkeypatch, factory, interval, policy):
    body = factory(tmp_path, seed=19)
    body["device"] = "cpu"
    body["recipe_snapshot"]["nodes"][0]["parameters"]["checkpoint_interval_batches"] = interval
    if policy is not None:
        body["initialization_policy"] = policy
    calls = []

    def observe_fit(trainer, model, *args, **kwargs):
        calls.append(dict(required=kwargs["require_resume"], exact=kwargs["exact_cpu_resume"],
                          global_index=kwargs["resume_store"].checkpoint_index is not None,
                          source=kwargs["resume_source_job_id"], root=kwargs["resume_source_root"]))
        assert all(parameter.device.type == "cpu" for parameter in model.parameters())
        raise RuntimeError("policy dispatch observation; training deliberately not called")

    monkeypatch.setattr(Trainer, "fit", observe_fit)
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=runner)) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        result = _wait(client, source)
        assert result["status"] == "failed" and "policy dispatch observation" in result["error"]
        assert calls == [dict(required=False, exact=bool(interval), global_index=not bool(interval),
                              source="", root=None)]
        response = client.post(f"/jobs/{source}/retry", json={"reason": "observe explicit dispatch only"})
        assert response.status_code == 202, response.text
        result = _wait(client, response.json()["job_id"])
        assert result["status"] == "failed" and "policy dispatch observation" in result["error"]
        client.app.state.manager.shutdown(wait=True)
        assert len(calls) == 2
        assert calls[-1] == dict(required=True, exact=bool(interval), global_index=False,
                                 source=source, root=tmp_path / "jobs" / source / "checkpoints/in_progress")
