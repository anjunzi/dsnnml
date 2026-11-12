"""Root fixed-seed export performs no optimizer updates and consumes failures."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_seed_root_delivery import (
    ROOT_DELIVERY_FIELD,
    execute_seeded_root_delivery,
    reserve_seeded_root_delivery,
)
from dsnnml.service.tpe_seed_root_execution import execute_owned_seeded_root
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_root_execution import registered_root


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU root and ONNX export")
@pytest.mark.parametrize("mode", ["success", "export_failed", "existing_target"])
def test_root_export_uses_fixed_complete_checkpoint_once(tmp_path, monkeypatch, mode):
    repository = registered_root(tmp_path)
    execute_owned_seeded_root(repository, tmp_path, "run")
    ready = reserve_seeded_root_delivery(repository, tmp_path, "run")
    root = tmp_path / "run"
    training = _files(root / "tpe")
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("root export retrained model"))
    if mode == "existing_target":
        target = root / "seeded-tpe-delivery"
        target.mkdir()
        (target / "sentinel").write_text("preserve existing")
        existing = _files(target)
        with pytest.raises(FileExistsError):
            execute_seeded_root_delivery(repository, tmp_path, "run")
        assert _files(target) == existing
    elif mode == "export_failed":
        def fail(*args, **kwargs):
            raise RuntimeError("injected root ONNX failure")
        monkeypatch.setattr(torch.onnx, "export", fail)
        with pytest.raises(RuntimeError, match="injected root ONNX failure"):
            execute_seeded_root_delivery(repository, tmp_path, "run")
    else:
        result = execute_seeded_root_delivery(repository, tmp_path, "run")
        assert result["export_performed"] and not result["publication_performed"]
        card = json.loads(Path(result["artifacts"]["base_card"]).read_text(encoding="utf-8"))
        hpo = card["training"]["hpo"]
        selected = ready["source"]["selection"]
        assert hpo["delivery_seed"] == 7 and hpo["selection_value"] == selected["selection_value"]
        assert hpo["delivery_seed_validation_value"] == selected["selected_receipt"]["record"]["best_val_loss"]
        session = ort.InferenceSession(result["artifacts"]["model"], providers=["CPUExecutionProvider"])
        with np.load(tmp_path / "data.npz", allow_pickle=False) as data:
            values = data["test_grids"][:2].reshape(2, -1)
        prediction = session.run(None, {"grids": values})[0]
        assert prediction.shape == (2, 2) and np.isfinite(prediction).all()
        for artifact in result["terminal"]["artifacts"].values():
            assert hashlib.sha256((root / artifact["path"]).read_bytes()).hexdigest() == artifact["sha256"]
    run = repository.get_run("run")
    terminal = run[ROOT_DELIVERY_FIELD]
    assert terminal["phase"] == ("exported" if mode == "success" else "failed")
    assert terminal["reserved_epochs"] == 8 and not terminal["publication_authorized"]
    assert terminal["charged_seconds"] == ready["charged_seconds"] + terminal["execution_elapsed_seconds"]
    assert run["status"] == "running" and _files(root / "tpe") == training
    files = _files(root)
    with pytest.raises(OrderConflictError):
        execute_seeded_root_delivery(repository, tmp_path, "run")
    assert repository.get_run("run") == run and _files(root) == files
