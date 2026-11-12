"""Public same-grid first-batch recovery on minimal CPU data."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_temporal_candidate_api import inline_runner
from tests.service.test_temporal_design_plan import recipe as derived_recipe
from tests.service.test_temporal_field_api import recipe, source, wait


@pytest.mark.parametrize("derived", [False, True])
def test_ordinary_http_first_batch_retry(tmp_path, monkeypatch, derived):
    raw = (derived_recipe if derived else recipe)()
    raw["nodes"][1]["parameters"].update(checkpoint_interval_batches=1, epochs=2)
    body = {"name": "same-grid batch test", "recipe_snapshot": raw,
            "data_bindings": {"pod.snapshots": source(tmp_path).to_dict()}, "device": "cpu"}
    jobs = tmp_path / "jobs"
    original = RunCheckpointStore.save

    def fail(self, payload, **kwargs):
        original(self, payload, **kwargs)
        if "ordinary_state" in payload and kwargs.get("completed_batches") == 1:
            raise OSError("test committed first temporal batch")

    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", fail)
            response = client.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            first = response.json()["job_id"]
            failed = wait(client, first)
        assert failed["status"] == "failed" and "committed first temporal batch" in failed["error"]
        response = client.post(f"/jobs/{first}/retry", json={})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = wait(client, target)
        assert result["status"] == "succeeded", result.get("error")
        for info in (result["summary"], client.get(f"/jobs/{target}/card").json()["training"]):
            assert info["resumed_from_epoch"] == 0 and info["resumed_from_batch"] == 1
            assert info["resume_source_job_id"] == first
        future = client.app.state.manager._futures.get(target)
        if future:
            future.result(timeout=10)
        assert not list((jobs / target / "checkpoints/in_progress").glob("*-resume.json"))
        assert list((jobs / first / "checkpoints/in_progress").glob("*-resume.json"))
