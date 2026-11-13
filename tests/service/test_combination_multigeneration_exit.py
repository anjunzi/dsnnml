"""Saved architectures and candidate weights survive repeated real service exits."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_temporal_api import request_body as request_body
from tests.service.test_cnn_temporal_component_recovery import saved_parameters
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_combination_service_exit import _interrupt, _recover, _source_artifacts
from tests.service.test_field_candidate_api import body as candidate_body
from tests.service.test_field_candidate_runtime import produced as produced


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_saved_temporal_epoch_service_exit(tmp_path, trained_source, request_body, mode):
    saved_parameters(request_body)
    original = files(trained_source)
    source = _interrupt(tmp_path / "epoch", trained_source.parent, request_body, mode, 1)
    _recover(trained_source.parent, source, mode, 1, temporal=True)
    assert files(trained_source) == original


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_saved_temporal_batch_and_completed_multigeneration_exit(tmp_path, trained_source, request_body, mode):
    definition = saved_parameters(request_body, interval=1)
    jobs = trained_source.parent
    encoder = files(trained_source)
    source = _interrupt(tmp_path / "first", jobs, request_body, mode, 0, batches=1)
    preserved = _source_artifacts(jobs / source)
    second = _interrupt(tmp_path / "second", jobs, {"idempotency_key": "complete-after-batch"}, mode, 2,
                        endpoint=f"/jobs/{source}/retry")
    assert _source_artifacts(jobs / source) == preserved
    target = _recover(jobs, second, mode, 2, temporal=True)
    with TestClient(create_app(jobs_dir=jobs)) as client:
        card = client.get(f"/jobs/{target}/card").json()
        assert card["extra"]["training_parameters"]["component_definition"] == definition
        assert client.get(f"/jobs/{target}").json()["attempt"] == 3
        events = client.get(f"/jobs/{second}/events").json()
        # The second epoch is durable before its event is emitted by the source.
        assert [e["epoch"] for e in events if e["event"] == "epoch"] == [1]
    assert _source_artifacts(jobs / source) == preserved
    assert files(trained_source) == encoder


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_field_candidate_multigeneration_service_exit(tmp_path, produced, mode):
    _, _, artifact, parent = produced
    original = files(parent)
    jobs = parent.parent
    source = _interrupt(tmp_path / "first", jobs, candidate_body(artifact), mode, 1,
                        endpoint=f"/jobs/{parent.name}/candidates")
    preserved = _source_artifacts(jobs / source)
    second = _interrupt(tmp_path / "second", jobs, {"idempotency_key": "field-next-generation"}, mode, 2,
                        endpoint=f"/jobs/{source}/retry")
    assert _source_artifacts(jobs / source) == preserved
    target = _recover(jobs, second, mode, 2)
    with TestClient(create_app(jobs_dir=jobs)) as client:
        result = client.get(f"/jobs/{target}").json()
        assert result["attempt"] == 3
        assert result["root_job_id"] == source
        preview = client.get(f"/jobs/{target}/candidate-parent-validation")
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
    assert _source_artifacts(jobs / source) == preserved
    assert files(parent) == original


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_ordinary_field_multigeneration_service_exit(tmp_path, produced, mode):
    import json

    _, _, _, parent = produced
    saved = json.loads((parent / "order.json").read_text("utf-8"))
    body = {key: saved[key] for key in ("name", "recipe_snapshot", "data_bindings",
                                       "requested_delivery_format", "delivery_options")}
    body["device"] = "cpu"
    body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 2
    jobs = parent.parent
    source = _interrupt(tmp_path / "first", jobs, body, mode, 1)
    preserved = _source_artifacts(jobs / source)
    second = _interrupt(tmp_path / "second", jobs, {"idempotency_key": "field-ordinary-next"}, mode, 2,
                        endpoint=f"/jobs/{source}/retry")
    _recover(jobs, second, mode, 2)
    assert _source_artifacts(jobs / source) == preserved
