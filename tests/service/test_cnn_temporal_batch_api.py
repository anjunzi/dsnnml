"""Public CNN/LSTM batch recovery, real one-epoch parents and two-epoch fits."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.cnn_temporal_graph import normalize_cnn_temporal_recipe
from dsnnml.domain.cnn_temporal_training import training_parameters_schema
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.domain.recovery_capabilities import recovery_capabilities
from dsnnml.service.app import create_app
from dsnnml.service.compute_device import ComputeDeviceError, ensure_candidate_device
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from scripts.generate_cnn_temporal_sample import sample_parameters
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_api import inline_runner
from tests.service.test_cnn_temporal_api import request_body as request_body  # noqa: F401
from tests.service.test_cnn_temporal_batch_training import OPTIONS
from tests.service.test_cnn_temporal_graph import recipe
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import trained_source as trained_source  # noqa: F401


@pytest.mark.parametrize("interval", [0, 1, 99])
def test_public_recipe_interval_and_cpu_contract(interval):
    raw = recipe("parent", "a" * 64, sample_parameters())
    raw["nodes"][1]["parameters"]["checkpoint_interval_batches"] = interval
    normalized = normalize_cnn_temporal_recipe(raw)
    graph = ModelGraph.from_dict(normalized)
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    assert profile.shape.value == "cnn_temporal_v1"
    capabilities = recovery_capabilities(profile)
    assert ("completed_batch" if interval else "completed_epoch") in str(capabilities)
    assert training_parameters_schema()["properties"]["checkpoint_interval_batches"]["default"] == 0
    if interval:
        for device in ("auto", "cuda:0"):
            with pytest.raises(ComputeDeviceError):
                ensure_candidate_device(normalized, device)


@pytest.mark.parametrize("interval", [True, -1, 1.5, "1"])
def test_public_recipe_rejects_invalid_interval(interval):
    raw = recipe("parent", "a" * 64, sample_parameters())
    raw["nodes"][1]["parameters"]["checkpoint_interval_batches"] = interval
    with pytest.raises(ValueError):
        normalize_cnn_temporal_recipe(raw)


def test_public_first_batch_retry_delivery_metadata(trained_source, request_body, monkeypatch):  # noqa: F811
    request_body["recipe_snapshot"]["nodes"][1]["parameters"] = dict(OPTIONS, checkpoint_interval_batches=1)
    before = files(trained_source)
    original = RunCheckpointStore.save
    def fail(self, payload, **kwargs):
        original(self, payload, **kwargs)
        if self.node_id == "cnn_temporal_lstm" and kwargs.get("completed_batches") == 1:
            raise OSError("test CNN temporal first batch saved")
    with TestClient(create_app(jobs_dir=trained_source.parent, runner=inline_runner())) as client:
        preview = client.post("/model-graphs/validate", json={"graph": request_body["recipe_snapshot"]})
        assert preview.status_code == 200 and preview.json()["production_ready"], preview.text
        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", fail)
            submitted = client.post("/production-orders", json=request_body)
            assert submitted.status_code == 202, submitted.text
            source = submitted.json()["job_id"]
            assert _wait(client, source)["status"] == "failed"
        origin = trained_source.parent / source
        source_before = files(origin)
        response = client.post(f"/jobs/{source}/retry", json={})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        status = _wait(client, target)
        assert status["status"] == "succeeded", status
        card = client.get(f"/jobs/{target}/card")
        assert card.status_code == 200, card.text
        training = card.json()["training"]
        assert training["resumed_from_epoch"] == 0 and training["resumed_from_batch"] == 1
        assert training["resume_source_job_id"] == source and training["checkpoint_interval_batches"] == 1
        assert len(training["history"]) == 2
        assert client.get(f"/jobs/{target}/model").status_code == 200
        assert files(origin) == source_before and files(trained_source) == before
