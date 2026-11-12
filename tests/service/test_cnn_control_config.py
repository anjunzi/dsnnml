"""Service configuration and closed admission; no job is enqueued or trained."""

import json
import os
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest

from dsnnml.service.cnn_control_config import (
    CNNControlServiceConfig,
    inspect_configured_order_control,
)
from dsnnml.service.job_manager import JobManager
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_cnn_control_assembly import assembly
from tests.service.test_cnn_control_order import order_fixture
from tests.service.test_cnn_control_qualification import manifest


def configured(tmp_path, monkeypatch):
    assets, orders = tmp_path / "assets", tmp_path / "orders"
    assets.mkdir()
    orders.mkdir()
    _, plan, registry, _, path = assembly(assets, monkeypatch)
    order = order_fixture(orders)
    config = CNNControlServiceConfig(registry.root, path)
    return order, config, path, plan


def test_config_is_immutable_and_rechecks_revocation(tmp_path, monkeypatch):
    order, config, path, plan = configured(tmp_path, monkeypatch)
    result = inspect_configured_order_control(order, device="cpu", config=config)
    assert result.budget_seconds == 30 and result.plan.training_ready is False
    with pytest.raises(FrozenInstanceError):
        config.registry_root = "other"
    path.write_text(json.dumps(manifest(plan, "revoked")))
    with pytest.raises(ValueError, match="qualification_revoked"):
        inspect_configured_order_control(order, device="cpu", config=config)


@pytest.mark.parametrize("fault", ["relative", "missing", "swapped", "empty"])
def test_invalid_configuration_does_not_create_paths(tmp_path, fault):
    registry = tmp_path / "registry"
    registry.mkdir()
    path = tmp_path / "qualifications.json"
    path.write_text("{}")
    first, second = {"relative": ("registry", path), "missing": (tmp_path / "missing", path),
        "swapped": (path, registry), "empty": ("", path)}[fault]
    with pytest.raises((ValueError, OSError)):
        CNNControlServiceConfig(first, second)
    assert not (tmp_path / "missing").exists()


def test_ordinary_order_needs_no_control_configuration(tmp_path):
    order = order_fixture(tmp_path)
    del order["training_control"]
    assert inspect_configured_order_control(order, device="cpu") is None


@pytest.mark.parametrize("configured_service", [False, True])
def test_manager_never_silently_queues_control_as_ordinary(tmp_path, monkeypatch, configured_service):
    order, config, _, _ = configured(tmp_path, monkeypatch)
    manager = JobManager(tmp_path / "jobs", cnn_control_config=config if configured_service else None)
    try:
        if configured_service and os.name != "nt":
            with pytest.raises(ValueError, match="requires Windows"):
                manager.submit_production_order(order=order)
            assert manager._orders.list_runs() == []
            assert not manager._futures
        elif configured_service:
            received = []
            def enqueue(info, snapshot, **kwargs):
                received.append(snapshot)
                return info
            monkeypatch.setattr(manager, "_enqueue_run", enqueue)
            info, _, _ = manager.submit_production_order(order=order)
            assert info["status"] == "pending"
            assert received == [order] and "training_control" in received[0]
        else:
            with pytest.raises(ValueError, match="not configured"):
                manager.submit_production_order(order=order)
            assert manager._orders.list_runs() == []
    finally:
        manager.shutdown(wait=True)


def test_direct_runner_cannot_ignore_control_field():
    context = SimpleNamespace(extra={"production_order": {"training_control": None}}, cancellation_token=None)
    with pytest.raises(ValueError, match="cannot use ordinary training"):
        DefaultJobRunner()(context)


def test_app_passes_config_as_service_state_only(tmp_path, monkeypatch):
    from dsnnml.service.app import create_app

    _, config, _, _ = configured(tmp_path, monkeypatch)
    app = create_app(jobs_dir=tmp_path / "jobs", cnn_control_config=config)
    try:
        assert app.state.manager._cnn_control_config is config
        assert "cnn_control_config" not in json.dumps(app.openapi(), ensure_ascii=False)
    finally:
        app.state.manager.shutdown(wait=True)


def test_ordinary_order_still_reaches_existing_enqueue_boundary(tmp_path, monkeypatch):
    order = order_fixture(tmp_path)
    del order["training_control"]
    manager = JobManager(tmp_path / "jobs")
    received = []

    def enqueue(info, snapshot, **kwargs):
        received.append(snapshot)
        return info  # no thread/worker dispatch in this test

    monkeypatch.setattr(manager, "_enqueue_run", enqueue)
    try:
        info, order_id, replayed = manager.submit_production_order(order=order)
        assert order_id == order["order_id"] and replayed is False
        assert info["status"] == "pending" and len(received) == 1
    finally:
        manager.shutdown(wait=True)
