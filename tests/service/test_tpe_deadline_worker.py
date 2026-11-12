"""Deadline wrappers must satisfy the actual owned worker cancellation protocol."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.tpe_cnn_execution import _Deadline
from tests.service.test_node_worker import _cancel_probe, _process_probe, _request


def test_nested_deadline_can_control_real_node_process(tmp_path):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("ProcessProbe", _process_probe))
    token = _Deadline(20, _Deadline(20, CancellationToken()))
    result = NodeProcessExecutor(timeout_seconds=20).execute(
        registry, _request(tmp_path), cancellation_token=token)
    assert result.metrics == {"process_count": 1}


def test_nested_deadline_preserves_cancel_reason():
    cancellation = CancellationToken()
    token = _Deadline(20, _Deadline(20, cancellation))
    assert not token.is_requested and token.reason == ""
    cancellation.request("operator stopped completion")
    assert token.is_requested and token.reason == "operator stopped completion"
    with pytest.raises(CancellationRequested, match="operator stopped completion"):
        token.raise_if_requested("nested_probe")


def test_outer_deadline_timeout_is_not_cancellation(monkeypatch):
    outer = _Deadline(5, None)
    token = _Deadline(20, outer)
    monkeypatch.setattr(outer, "elapsed", lambda: 6.)
    with pytest.raises(TimeoutError, match="cooperative time budget exhausted"):
        _ = token.is_requested


def test_nested_deadline_propagates_cancel_after_worker_starts(tmp_path):
    marker = tmp_path / "cancel-probe-started"

    class CancelOnStart(CancellationToken):
        @property
        def is_requested(self):
            if marker.exists():
                self.request("stop nested worker")
            return super().is_requested

    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CancelProbe", _cancel_probe))
    token = _Deadline(20, _Deadline(20, CancelOnStart()))
    with pytest.raises(CancellationRequested) as failure:
        NodeProcessExecutor(timeout_seconds=20, cancel_grace_seconds=2).execute(
            registry, _request(tmp_path, component="CancelProbe"), cancellation_token=token)
    assert marker.exists() and failure.value.reason == "stop nested worker"
