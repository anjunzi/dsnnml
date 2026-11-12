"""Removed runtime overrides cannot silently disagree with the graph."""
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.blackbox_execution import execute_graph_native_blackbox
from dsnnml.training.builder import build_parquet_config
from dsnnml.training.parquet_data import make_parquet_loaders
from tests.service.test_blackbox_execution import _profile, _bindings
from dsnnml.service.blackbox_execution import build_graph_native_blackbox_config
from tests.service.test_lstm_snapshot_api import _request


@pytest.mark.parametrize("value", [{"batch_size": 1}, {}, None, 1])
def test_old_runtime_key_rejected_before_data_access(value):
    context = SimpleNamespace(runtime=SimpleNamespace(metadata={
        "execution_shape": "graph_native_blackbox", "overrides": value}))
    with pytest.raises(ValueError, match="overrides.*unsupported"):
        execute_graph_native_blackbox(context)


@pytest.mark.parametrize("value", [{"batch_size": 1}, {}, None])
def test_http_rejects_old_override_field_without_run(tmp_path, value):
    body = _request(tmp_path)
    body["overrides"] = value
    def forbidden(context):
        pytest.fail("invalid old request must not execute")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []


def test_graph_batch_size_reaches_actual_loader(tmp_path):
    body = _request(tmp_path)
    params = body["recipe_snapshot"]["nodes"][0]["parameters"]
    params["batch_size"] = 4
    profile = _profile(parameters=params)
    config = build_graph_native_blackbox_config(profile, _bindings(profile, tmp_path / "windows.parquet"),
        job_id="inspect-only", job_dir=tmp_path / "not-created")
    data = build_parquet_config(config)
    loaders = make_parquet_loaders(data)
    assert config.training.batch_size == data.batch_size == 4
    assert all(loader.batch_size == 4 for loader in loaders)
    assert next(iter(loaders[0]))[0].shape[0] == 4
    assert not (tmp_path / "not-created").exists()
