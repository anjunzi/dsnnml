"""The optional smoke transport must exercise and stop a real loopback server."""

from __future__ import annotations

import json
import multiprocessing
import os
import socket
from urllib.parse import urlparse

import numpy as np
import pytest

from scripts.verify_minimal_anomaly_dataset import verify
from tests.service.test_anomaly_api import _dataset, _request


@pytest.mark.parametrize("with_candidate", [False, True])
def test_http_smoke_trains_over_loopback_tcp_and_closes_its_server(tmp_path, with_candidate):
    dataset = tmp_path / "windows.npz"
    _dataset(dataset)
    request = tmp_path / "order.json"
    order = _request(dataset)
    order["data_bindings"]["detector.training_data"]["metadata"]["synthetic"] = True
    request.write_text(json.dumps(order), encoding="utf-8")
    baseline = {process.pid for process in multiprocessing.active_children()}
    candidate_request = None
    if with_candidate:
        from scripts.generate_minimal_anomaly_dataset import generate

        paths = generate(tmp_path / "generated", include_candidate=True)
        request, candidate_request = paths["request"], paths["candidate_request"]
    result = verify(request, tmp_path / "jobs", 90, "cpu", transport="http", candidate_request=candidate_request)
    assert result["status"] == "succeeded"
    assert result["device"] == "cpu"
    assert result["executor"] == "node_process"
    assert result["transport"] == "http"
    assert result["service_pid"] != os.getpid()
    address = urlparse(result["service_url"])
    assert address.scheme == "http"
    assert address.hostname == "127.0.0.1"
    assert address.port > 0
    assert result["onnx_bytes"] > 0
    assert result["scope"] == "synthetic smoke only; not engineering accuracy acceptance"
    assert set(result["metrics"]) == {
        "roc_auc", "f1", "precision", "recall", "false_positive_rate",
    }
    with socket.socket() as connection:
        connection.settimeout(0.5)
        assert connection.connect_ex((address.hostname, address.port)) != 0
    assert {process.pid for process in multiprocessing.active_children()} <= baseline
    if with_candidate:
        child = result["candidate"]
        assert child["status"] == "succeeded" and child["parent_unchanged"]
        assert not child["auto_publish"]
        assert child["assessment"]["observation_unit"] == "window"
        assert child["assessment"]["datasets"]["retention_data"]["sample_count"] == 8


def test_http_smoke_preflight_failure_still_stops_its_owned_server(tmp_path):
    dataset = tmp_path / "invalid.npz"
    np.savez(dataset, unrelated=np.ones(4))
    request = tmp_path / "order.json"
    request.write_text(json.dumps(_request(dataset)), encoding="utf-8")
    baseline = {process.pid for process in multiprocessing.active_children()}
    with pytest.raises(RuntimeError, match="dataset preflight failed"):
        verify(request, tmp_path / "jobs", 90, transport="http")
    assert {process.pid for process in multiprocessing.active_children()} <= baseline
    assert not list((tmp_path / "jobs").glob("*/status.json"))


def test_existing_four_argument_verify_remains_in_process(tmp_path):
    dataset = tmp_path / "windows.npz"
    _dataset(dataset)
    request = tmp_path / "order.json"
    request.write_text(json.dumps(_request(dataset)), encoding="utf-8")
    result = verify(request, tmp_path / "jobs", 90, "cpu")
    assert result["status"] == "succeeded"
    assert result["transport"] == "in-process"
    assert "service_url" not in result
    assert "service_pid" not in result
