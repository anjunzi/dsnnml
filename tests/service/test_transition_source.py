import json

import pyarrow as pa
import pytest
from fastapi.testclient import TestClient

from dsnnml.service import transition_source as module
from dsnnml.service.app import create_app
from dsnnml.service.sensitivity_source import _digest
from dsnnml.service.transition_data import evaluate_transition_parquet
from tests.service.test_coverage_parquet import request as parquet_request
from tests.service.test_service import _production_request, _wait_terminal
from tests.service.test_transition_worker import source


def test_actual_dual_run_sources_and_changed_order(tmp_path, monkeypatch):
    high, low, body = source(tmp_path)
    pending = [high, low]

    def deliver(ctx):
        path = ctx.job_dir / "onnx/blackbox_step.onnx"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pending.pop(0))
        return {"training_performed": False}

    app = create_app(jobs_dir=tmp_path / "jobs", runner=deliver)
    with TestClient(app) as client:
        for side in ("high", "low"):
            response = client.post("/production-orders", json=_production_request(requested_delivery_format="onnx"))
            assert response.status_code == 202, response.text
            job = response.json()["job_id"]
            assert _wait_terminal(client, job)["status"] == "succeeded"
            body[side].pop("model_id")
            body[side]["job_id"] = job
        manager = app.state.manager
        before = {p: p.read_bytes() for ref in (body["high"], body["low"])
                  for p in (manager.jobs_dir / ref["job_id"]).rglob("*") if p.is_file()}
        report = module.evaluate_transition_sources(manager, **body)
        assert report["report"]["outputs"] == [[11.], [7.], [3.]]
        assert report["model_execution_verified"] and not report["dataset_binding_verified"]
        assert report["input_request_sha256"] == _digest(body)
        assert report["report_sha256"] == _digest({k: v for k, v in report.items() if k != "report_sha256"})
        assert before == {p: p.read_bytes() for p in before}
        assert len(client.get("/jobs").json()["jobs"]) == 2
        artifact = parquet_request(tmp_path, pa.table({"x": [1., 1., 1.], "t": [0., .5, 1.]}))["artifact"]
        bound = evaluate_transition_parquet(manager, body["high"], body["low"], artifact,
            input_columns=["x"], time_column="t", row_start=0, row_stop=3, window=body["window"])
        assert bound["evaluation"] == report
        assert bound["dataset_binding_verified"]
        assert bound["dataset"]["checksum"] == artifact["checksum"]
        for side in ("high", "low"):
            def mutate(*args, **kwargs):
                path = manager.order_path(body[side]["job_id"])
                order = json.loads(path.read_text(encoding="utf-8"))
                order["name"] = "changed during transition"
                path.write_text(json.dumps(order), encoding="utf-8")
                return report["report"]

            monkeypatch.setattr(module, "transition_isolated", mutate)
            with pytest.raises(ValueError, match="authority"):
                module.evaluate_transition_sources(manager, **body)
            path = manager.order_path(body[side]["job_id"])
            path.write_bytes(before[path])


@pytest.mark.parametrize("bad", [{"path": "external.onnx"}, {}, None])
def test_no_arbitrary_model_paths(bad):
    with pytest.raises(ValueError, match="references"):
        module.evaluate_transition_sources(None, bad, bad, [], [], {})


def test_cancel_before_source_access():
    ref = dict(job_id="source", model_sha256="a" * 64, input_names=["x"], input_units=["1"],
               output_names=["y"], output_units=["1"])

    def cancel():
        raise RuntimeError("canceled")

    with pytest.raises(RuntimeError, match="canceled"):
        module.evaluate_transition_sources(None, ref, ref, [], [], {}, check_cancelled=cancel)
