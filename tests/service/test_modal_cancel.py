"""HTTP cooperative cancellation at a committed CPU epoch, without timing guesses."""

import json
import threading

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.domain.test_modal_production import graph
from tests.service.test_cnn_api import _wait
from tests.service.test_modal_dataset import artifact


def test_modal_cancel_after_committed_epoch_preserves_progress(tmp_path, monkeypatch):
    committed, release = threading.Event(), threading.Event()
    original = RunCheckpointStore.save

    def save(store, payload, **kwargs):
        path = original(store, payload, **kwargs)
        if store.component == "ModalTruncationCompensator" and kwargs["completed_epoch"] == 1:
            committed.set()
            if not release.wait(20):
                raise AssertionError("test did not release committed epoch")
        return path

    monkeypatch.setattr(RunCheckpointStore, "save", save)
    recipe = graph()
    recipe["nodes"][0]["parameters"].update(hidden=4, epochs=2, batch_size=2)
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("ModalTruncationCompensator"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=runner)) as client:
        response = client.post("/production-orders", json={
            "name": "cancel modal", "device": "cpu", "recipe_snapshot": recipe,
            "data_bindings": {"modal.training_data": artifact(tmp_path)}, "acceptance_criteria": [],
        })
        assert response.status_code == 202, response.text
        identifier = response.json()["job_id"]
        try:
            assert committed.wait(20), "training did not commit its first epoch"
            canceled = client.post(f"/jobs/{identifier}/cancel", json={"reason": "test cooperative cancellation"})
            assert canceled.status_code == 200, canceled.text
        finally:
            release.set()
        result = _wait(client, identifier)
        assert result["status"] == "canceled", result
        assert client.get(f"/jobs/{identifier}/model").status_code != 200
        assert client.post(f"/jobs/{identifier}/retry", json={}).status_code == 409
    root = tmp_path / "jobs" / identifier
    manifests = list((root / "modal/in_progress").glob("*-resume.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
    assert manifest["completed_epoch"] == 1
    assert (root / "modal/in_progress" / manifest["checkpoint_file"]).is_file()
    events = [json.loads(line) for line in (root / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [event["epoch"] for event in events if event["event"] == "epoch"] == [1]
    assert not any(event["event"] == "run_end" and event.get("phase") == "training" for event in events)
