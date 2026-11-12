"""Preserve real partial publication evidence when cancellation rollback fails."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from dsnnml._paths import io_path, plain_path
from dsnnml.service import tpe_root_dispatch as dispatch
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_completion import complete_tpe_run
from dsnnml.service.tpe_delivery_failure import inspect_closed_delivery_failure
from dsnnml.service.tpe_failure_completion import (
    close_delivery_cancellation,
    close_delivery_failure,
)
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_partial_publication_cancellation import _cancel_at
from tests.service.test_tpe_root_dispatch import _setup


def _unrestorable_publication(context):
    target = context.runtime.local_workspace() / "onnx/blackbox_step.onnx"
    unlink = Path.unlink

    def unavailable(path, *args, **kwargs):
        if plain_path(path) == plain_path(target):
            raise OSError("owned test cannot roll back published model")
        return unlink(path, *args, **kwargs)

    Path.unlink = unavailable
    return _cancel_at(context, "cnn_publish")


@pytest.mark.parametrize("extended", [False, True])
def test_rollback_fault_injection_matches_io_path(tmp_path, monkeypatch, extended):
    target = tmp_path / "onnx/blackbox_step.onnx"
    other = tmp_path / "unrelated"
    other.write_bytes(b"owned test file")
    context = SimpleNamespace(runtime=SimpleNamespace(local_workspace=lambda: tmp_path))

    def cancel_at(context, point):
        assert point == "cnn_publish"
        other.unlink()
        (io_path(target) if extended else target).unlink()

    # The worker replaces Path.unlink directly; restore it even after failure.
    monkeypatch.setattr(Path, "unlink", Path.unlink)
    monkeypatch.setattr(__name__ + "._cancel_at", cancel_at)
    with pytest.raises(OSError, match="owned test cannot roll back published model"):
        _unrestorable_publication(context)
    assert not other.exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
def test_cancel_rollback_failure_preserves_recovery_evidence(tmp_path, monkeypatch):
    repo, root = _setup(tmp_path)
    monkeypatch.setattr(dispatch, "_publication_worker", _unrestorable_publication)
    with pytest.raises(NodeExecutionError) as raised:
        dispatch.execute_root_delivery(repo, tmp_path, root.name)
    assert not hasattr(raised.value, "tpe_settlement_error")
    run = repo.get_run(root.name)
    assert run["tpe_publication"]["phase"] == "failed"
    assert run["tpe_publication"]["error_type"] == "_PublicationRollbackError"
    assert run["tpe_publication_settlement"]["phase"] == "failed"
    recovery = list(root.glob(".cnn-delivery-*/recovery.json"))
    assert len(recovery) == 1
    records = json.loads(recovery[0].read_text(encoding="utf-8"))["unrestored_files"]
    model = root / "onnx/blackbox_step.onnx"
    assert any(Path(item["destination"]) == model and item["backup"] is None for item in records)
    assert model.is_file() and not (root / "tpe-publication.json").exists()
    preserved = _files(recovery[0].parent)
    model_bytes = model.read_bytes()
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        close_delivery_cancellation(repo, tmp_path, root.name, reason="not cleanly canceled")
    with pytest.raises(ValueError):
        complete_tpe_run(repo, tmp_path, root.name)
    assert repo.get_run(root.name) == before and _files(root) == files
    final, reused = close_delivery_failure(repo, tmp_path, root.name, error="owned rollback failure")
    assert final["status"] == "failed" and not reused
    proof = inspect_closed_delivery_failure(ReadOnlyRunRepository(repo.db_path), tmp_path, root.name)
    assert proof["phase"] == "failed" and not proof["recovery_authorized"]
    assert close_delivery_failure(repo, tmp_path, root.name, error="owned rollback failure") == (final, True)
    assert _files(recovery[0].parent) == preserved and model.read_bytes() == model_bytes
