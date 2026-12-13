"""Synthetic CNN smoke owns and tears down its actual loopback service."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import socket
from urllib.parse import urlparse

import numpy as np
import pytest

from scripts.verify_minimal_cnn_dataset import verify
from tests.service.test_cnn_api import _dataset, _request


def test_cnn_http_smoke_and_server_teardown(tmp_path):
    dataset = tmp_path / "grids.npz"
    _dataset(dataset)
    request = tmp_path / "order.json"
    order = _request(dataset)
    artifact = order["data_bindings"]["cnn.training_data"]
    artifact["metadata"]["synthetic"] = True
    artifact["checksum"] = "sha256:" + hashlib.sha256(dataset.read_bytes()).hexdigest()
    request.write_text(json.dumps(order), encoding="utf-8")
    baseline = {process.pid for process in multiprocessing.active_children()}
    result = verify(request, tmp_path / "jobs", 90, transport="http")
    assert result["status"] == "succeeded"
    assert result["device"] == "cpu"
    assert result["transport"] == "http"
    assert result["service_pid"] != os.getpid()
    assert result["executor"] == "node_process"
    assert result["input_grid_shape"] == [2, 4, 5]
    assert result["output_count"] == 2
    assert result["dataset_checksum"] == artifact["checksum"]
    assert result["acceptance_status"] == "not_requested"
    address = urlparse(result["service_url"])
    assert address.hostname == "127.0.0.1"
    with socket.socket() as connection:
        connection.settimeout(0.5)
        assert connection.connect_ex((address.hostname, address.port)) != 0
    assert {process.pid for process in multiprocessing.active_children()} <= baseline


def test_cnn_failed_preflight_stops_server_without_creating_job(tmp_path):
    dataset = tmp_path / "invalid.npz"
    np.savez(dataset, unrelated=np.ones(4))
    request = tmp_path / "order.json"
    request.write_text(json.dumps(_request(dataset)), encoding="utf-8")
    baseline = {process.pid for process in multiprocessing.active_children()}
    with pytest.raises(RuntimeError, match="dataset preflight failed"):
        verify(request, tmp_path / "jobs", 90, transport="http")
    assert {process.pid for process in multiprocessing.active_children()} <= baseline
    assert not list((tmp_path / "jobs").glob("*/status.json"))


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_cnn_smoke_rejects_invalid_deadline_before_reading_files(tmp_path, timeout):
    with pytest.raises(ValueError, match="timeout"):
        verify(tmp_path / "missing.json", tmp_path / "jobs", timeout)
