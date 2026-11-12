import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import benchmark_execution as execution
from dsnnml.service.app import create_app
from dsnnml.service.sensitivity_source import _digest
from tests.inference import test_sensitivity as fixtures
from tests.inference.test_benchmark import case
from tests.service.test_service import _production_request, _wait_terminal


def test_actual_service_delivery_and_source_mutation(tmp_path, monkeypatch):
    fixtures.registered.__wrapped__(tmp_path)
    raw = (tmp_path / "linear.onnx").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    def deliver(ctx):
        path = ctx.job_dir / "onnx/blackbox_step.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return {"training_performed": False}
    app = create_app(jobs_dir=tmp_path / "jobs", runner=deliver)
    with TestClient(app) as client:
        body = _production_request(requested_delivery_format="onnx")
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        assert _wait_terminal(client, job)["status"] == "succeeded"
        manager = app.state.manager
        before = {p: p.read_bytes() for p in (manager.jobs_dir / job).rglob("*") if p.is_file()}
        report = execution.evaluate_benchmark_source(manager, job, digest, [case()])
        assert report["model_execution_verified"] and not report["dataset_binding_verified"]
        assert report["report"]["report"]["all_passed"]
        assert report["report_sha256"] == _digest({k: v for k, v in report.items() if k != "report_sha256"})
        assert report["source"]["order_id"] == manager._orders.get_run_with_order(job)["order"]["order_id"]
        assert before == {p: p.read_bytes() for p in before}
        assert len(client.get("/jobs").json()["jobs"]) == 1

        def change_source(*args, **kwargs):
            order = json.loads(manager.order_path(job).read_text(encoding="utf-8"))
            order["name"] = "changed during analysis"
            manager.order_path(job).write_text(json.dumps(order), encoding="utf-8")
            return report["report"]
        monkeypatch.setattr(execution, "benchmark_isolated", change_source)
        with pytest.raises(ValueError, match="authority"):
            execution.evaluate_benchmark_source(manager, job, digest, [case()])


@pytest.mark.parametrize("job", ["../elsewhere", "", None])
def test_invalid_id_never_reads_repository(job):
    with pytest.raises(ValueError, match="identity"):
        execution.read_benchmark_source(None, job, "a" * 64)
