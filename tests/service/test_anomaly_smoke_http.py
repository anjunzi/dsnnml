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


def test_http_smoke_trains_over_loopback_tcp_and_closes_its_server(tmp_path):
    dataset = tmp_path / "windows.npz"
    _dataset(dataset)
    request = tmp_path / "order.json"
    request.write_text(json.dumps(_request(dataset)), encoding="utf-8")
    baseline = {process.pid for process in multiprocessing.active_children()}
    result = verify(request, tmp_path / "jobs", 90, "cpu", transport="http")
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
