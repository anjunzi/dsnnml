"""Public ordinary epoch retry, using only minimum synthetic CPU data."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_temporal_candidate_api import inline_runner
from tests.service.test_temporal_design_plan import recipe as derived_recipe
from tests.service.test_temporal_field_api import recipe, source, wait


@pytest.mark.parametrize("derived", [False, True])
@pytest.mark.parametrize("failure", ["epoch", "publish", "corrupt", "retry_again"])
def test_public_epoch_recovery(tmp_path, monkeypatch, derived, failure):
    from dsnnml.models.reduction import PODReducer
    fits, saves = [], []
    pod_fit, save_epoch = PODReducer.fit, RunCheckpointStore.save
    # The execution handler imports the artifact publisher locally.
    from dsnnml.training import temporal_field_artifact as artifacts

    publish = artifacts.save_temporal_field

    def counted(*args, **kwargs):
        fits.append(True)
        return pod_fit(*args, **kwargs)

    def interrupted(store, payload, **kwargs):
        result = save_epoch(store, payload, **kwargs)
        if "ordinary_state" in payload:
            saves.append((store.run_id, kwargs["completed_epoch"]))
            if len(saves) == 1:
                raise RuntimeError("injected durable epoch failure")
            if failure == "retry_again" and len(saves) == 2:
                raise RuntimeError("injected failure after carrying restored epoch")
        return result

    failed_publish = []

    def failed_once(*args, **kwargs):
        if not failed_publish:
            failed_publish.append(True)
            raise RuntimeError("injected final model publication failure")
        return publish(*args, **kwargs)

    monkeypatch.setattr(PODReducer, "fit", counted)
    if failure == "publish":
        monkeypatch.setattr(artifacts, "save_temporal_field", failed_once)
    else:
        monkeypatch.setattr(RunCheckpointStore, "save", interrupted)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=inline_runner())) as client:
        body = {"name": "ordinary CPU resume", "recipe_snapshot": derived_recipe() if derived else recipe(),
                "data_bindings": {"pod.snapshots": source(tmp_path).to_dict()}, "device": "cpu"}
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        first = response.json()["job_id"]
        assert wait(client, first)["status"] == "failed"
        if failure == "corrupt":
            path = next((tmp_path / "jobs" / first / "checkpoints/in_progress").glob("*.pt"))
            path.write_bytes(b"broken checkpoint")
        retry = client.post(f"/jobs/{first}/retry", json={})
        assert retry.status_code == 202, retry.text
        current = retry.json()["job_id"]
        info = wait(client, current)
        if failure == "corrupt":
            assert info["status"] == "failed"
            assert "integrity" in str(info.get("error"))
            return
        if failure == "retry_again":
            assert info["status"] == "failed"
            retry = client.post(f"/jobs/{current}/retry", json={})
            assert retry.status_code == 202, retry.text
            first, current = current, retry.json()["job_id"]
            info = wait(client, current)
        assert info["status"] == "succeeded", info.get("error")
        card = client.get(f"/jobs/{current}/card").json()
        assert card["training"]["resume_supported"]
        assert card["training"]["resumed_from_epoch"] == (2 if failure == "publish" else 1)
        assert card["training"]["resume_source_job_id"] == first
        assert info["summary"]["resumed_from_epoch"] == card["training"]["resumed_from_epoch"]
        assert len(fits) == 1
