"""Actual checkpoint/journal and partial delivery crash boundaries, not mocks of receipts."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import onnx  # noqa: F401 -- Windows native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml._paths import io_path, plain_path
from dsnnml.service.app import create_app
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_cnn_api import _dataset, _request, _wait
from tests.service.test_cnn_search_supervised_windows import _registry, runner
from tests.service.test_cnn_search_supervised_windows import (
    test_owned_windows_keep_exact_weights_selection_and_update_count as _run_window,
)

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows owned supervision receipt")


def _exit_after_pointer_before_journal(ctx):
    original = RunCheckpointStore.save
    def save(self, *args, **kwargs):
        original(self, *args, **kwargs)
        os._exit(23)
    with patch.object(RunCheckpointStore, "save", save):
        return execute_cnn_field(ctx)


def pointer_registry(component):
    return _registry(_exit_after_pointer_before_journal)


def _exit_after_first_publication(ctx):
    original = os.replace
    final_model = ctx.runtime.local_workspace() / "onnx/blackbox_step.onnx"
    def replace(source, destination):
        result = original(source, destination)
        if plain_path(destination) == plain_path(final_model):
            os._exit(23)
        return result
    with patch.object(os, "replace", replace):
        return execute_cnn_field(ctx)


def publication_registry(component):
    return _registry(_exit_after_first_publication)


@pytest.mark.parametrize("prefixed", [False, True])
def test_publication_fault_hook_matches_the_actual_io_destination(tmp_path, monkeypatch, prefixed):
    source = tmp_path / "staged.onnx"
    source.write_bytes(b"partial delivery")
    target = tmp_path / "onnx/blackbox_step.onnx"
    target.parent.mkdir()
    exits = []

    class InjectedExit(Exception):
        pass

    def exit_after_publish(code):
        exits.append(code)
        raise InjectedExit()

    def publish(context):
        os.replace(source, io_path(target) if prefixed else target)

    monkeypatch.setattr(os, "_exit", exit_after_publish)
    monkeypatch.setattr(__name__ + ".execute_cnn_field", publish)
    context = SimpleNamespace(runtime=SimpleNamespace(local_workspace=lambda: tmp_path))
    with pytest.raises(InjectedExit):
        _exit_after_first_publication(context)
    assert exits == [23]
    assert target.read_bytes() == b"partial delivery"
    assert not source.exists()


def test_half_published_custom_search_recovers_without_updates(tmp_path):
    _run_window(tmp_path, publication_registry, True, 0, 4)


def test_committed_but_unlinked_checkpoint_is_not_guessed_as_recoverable(tmp_path, monkeypatch):
    path = tmp_path / "data.npz"
    _dataset(path)
    body = _request(path)
    body["recipe_snapshot"]["nodes"][0]["parameters"].update(checkpoint_interval_batches=1,
        hpo=dict(search_space={"lr": [.001]}, max_trials=1, timeout_seconds=120, seed=9))
    app = create_app(jobs_dir=tmp_path / "jobs", runner=runner(pointer_registry))
    with TestClient(app) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        assert _wait(client, source)["status"] == "failed"
        manager = app.state.manager
        root = manager._job_dir(source)
        assert list(root.glob("hpo/*/supervised-exit.json"))
        assert list(root.glob("hpo/*/trial-*/checkpoints/in_progress/*-resume.json"))
        before = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        jobs = client.get("/jobs").json()
        def forbidden(*args, **kwargs):
            pytest.fail("unlinked progress must not enqueue")
        monkeypatch.setattr(manager, "_enqueue_run", forbidden)
        preview = client.post(f"/jobs/{source}/retry/validate", json={}).json()
        assert not preview["eligible"] and preview["issues"][0]["code"] == "HPO_RECOVERY_NOT_READY"
        assert client.post(f"/jobs/{source}/retry", json={}).status_code == 409
        assert jobs == client.get("/jobs").json()
        assert before == {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
