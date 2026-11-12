"""Real fixed-seed ONNX export without additional Adam steps; no publication."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_seed_delivery_execution import execute_seeded_delivery
from dsnnml.service.tpe_seed_delivery_reservation import reserve_seeded_delivery
from dsnnml.service.tpe_seed_dispatch import execute_owned_seeded_retry
from dsnnml.service.tpe_seed_preparation import prepare_seeded_retry
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from dsnnml.service.tpe_seed_settlement import DELIVERY_FIELD
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_authority import owned
from tests.service.test_tpe_seed_retry_plan import _partial_seed_worker


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU training source")
@pytest.mark.parametrize("mode", ["success", "export_failed"])
def test_fixed_seed_export_preserves_training_and_consumes_claim(tmp_path, monkeypatch, mode):
    repository = owned(tmp_path, real=True, worker=_partial_seed_worker, max_reserved_epochs=12)
    reserve_seeded_retry(repository, tmp_path, "run", "child")
    prepare_seeded_retry(repository, tmp_path, "run", "child")
    execute_owned_seeded_retry(repository, tmp_path, "child")
    ready = reserve_seeded_delivery(repository, tmp_path, "child")
    before = _files(tmp_path / "child/tpe")
    source = _files(tmp_path / "run"), repository.get_run_with_order("run")
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("export retrained model"))
    if mode == "export_failed":
        def fail(*args, **kwargs):
            raise RuntimeError("injected ONNX export failure")
        monkeypatch.setattr(torch.onnx, "export", fail)
        with pytest.raises(RuntimeError, match="injected ONNX export failure"):
            execute_seeded_delivery(repository, tmp_path, "child")
        terminal = repository.get_run("child")[DELIVERY_FIELD]
        assert terminal["phase"] == "failed"
    else:
        result = execute_seeded_delivery(repository, tmp_path, "child")
        terminal = result["terminal"]
        assert terminal["phase"] == "exported" and not result["publication_performed"]
        card = json.loads(Path(result["artifacts"]["base_card"]).read_text(encoding="utf-8"))
        hpo = card["training"]["hpo"]
        selected = ready["selection"]
        assert hpo["delivery_seed"] == 7 and hpo["selection_value"] == selected["selection_value"]
        assert hpo["delivery_seed_validation_value"] == selected["selected_receipt"]["record"]["best_val_loss"]
        session = ort.InferenceSession(result["artifacts"]["model"], providers=["CPUExecutionProvider"])
        with np.load(tmp_path / "data.npz", allow_pickle=False) as data:
            values = data["test_grids"][:2].reshape(2, -1)
        prediction = session.run(None, {"grids": values})[0]
        assert prediction.shape == (2, 2) and np.isfinite(prediction).all()
        for artifact in terminal["artifacts"].values():
            assert hashlib.sha256((tmp_path / "child" / artifact["path"]).read_bytes()).hexdigest() == artifact["sha256"]
    assert terminal["reserved_epochs"] == 9 and not terminal["publication_authorized"]
    assert terminal["charged_seconds"] == ready["charged_seconds"] + terminal["execution_elapsed_seconds"]
    assert _files(tmp_path / "child/tpe") == before
    assert (_files(tmp_path / "run"), repository.get_run_with_order("run")) == source
    assert repository.get_run("child")["status"] == "running"
    with pytest.raises(OrderConflictError):
        execute_seeded_delivery(repository, tmp_path, "child")


@pytest.mark.parametrize("occupied", [False, True])
@pytest.mark.parametrize("length", [240, 280])
def test_long_export_directory_preserves_claim_and_failure_receipt(tmp_path, monkeypatch, length, occupied):
    """Real SQL claim/terminal and directory I/O; lineage/numerics are doubles."""
    from dsnnml._paths import io_path
    from dsnnml.service import tpe_seed_delivery_execution as module
    from dsnnml.service.tpe_seed_delivery_source import RECOVERY_FIELD

    repository = owned(tmp_path)
    root = tmp_path / ("x" * max(1, length - len(str(tmp_path)) - 1))
    workspace = root / "child"
    directory = workspace / "seeded-tpe-delivery"
    io_path(workspace).mkdir(parents=True)
    if occupied:
        io_path(directory).mkdir()
        io_path(directory / "partial.json").write_bytes(b"retained partial")
    bill = dict(phase="delivery_ready", charged_seconds=1., remaining_seconds=300.,
                reserved_epochs=8, journal_sha256="a" * 64)
    ready = dict(phase="reserved", run_id="child", source=bill, delivery_authorized=False,
                 charged_seconds=2., remaining_seconds=299., verification_elapsed_seconds=1.,
                 reserved_epochs=8, selection={})
    run = {**repository.get_run("child"), RECOVERY_FIELD: bill, DELIVERY_FIELD: ready}
    with repository._connect() as connection:
        repository._upsert_run(connection, run)
    authorities = [repository.get_run_with_order(name) for name in ("run", "child")]
    monkeypatch.setattr(module, "capture_seeded_retry_chain", lambda *args, **kwargs: authorities)
    monkeypatch.setattr(module, "inspect_delivery_source", lambda *args, **kwargs: bill)
    monkeypatch.setattr(module, "inspect_seeded_selection", lambda *args, **kwargs: {})

    def fail_export(*args):
        raise RuntimeError("injected numerical export; no training")

    monkeypatch.setattr(module, "_export_selected_seed", fail_export)
    source = repository.get_run_with_order("run"), _files(tmp_path / "run")
    if occupied:
        before = _files(workspace)
        with pytest.raises(FileExistsError):
            execute_seeded_delivery(repository, root, "child")
        assert _files(workspace) == before
        assert repository.get_run("child")[DELIVERY_FIELD]["phase"] == "executing"
    else:
        with pytest.raises(RuntimeError, match="injected numerical export"):
            execute_seeded_delivery(repository, root, "child")
        terminal = json.loads(io_path(directory / "terminal.json").read_text())
        assert terminal["phase"] == "failed" and terminal["reserved_epochs"] == 8
        assert not terminal["publication_authorized"]
        assert terminal["charged_seconds"] == ready["charged_seconds"] + terminal["execution_elapsed_seconds"]
        assert repository.get_run("child")[DELIVERY_FIELD] == {**ready, **terminal}
    assert repository.get_run("child")["status"] == "running"
    assert (repository.get_run_with_order("run"), _files(tmp_path / "run")) == source
    before = _files(workspace)
    with pytest.raises(OrderConflictError):
        execute_seeded_delivery(repository, root, "child")
    assert _files(workspace) == before


@pytest.mark.parametrize("length", [240, 280])
def test_long_selected_export_copies_cards_and_keeps_logical_identity(tmp_path, monkeypatch, length):
    """Real selected-export I/O; synthetic tensors/selection are not numerical proof."""
    from types import SimpleNamespace

    from dsnnml._paths import io_path
    from dsnnml.service import tpe_seed_delivery_execution as module
    from dsnnml.service.node_runner import (
        NodeExecutionContext,
        NodeExecutionResult,
        NodeRuntimeResources,
    )
    from dsnnml.service.tpe_cnn_execution import _Deadline

    workspace = tmp_path / ("x" * max(1, length - len(str(tmp_path)) - 1))
    root = workspace / "seeded-tpe-delivery"
    io_path(root).mkdir(parents=True)
    context = NodeExecutionContext(component="CNNFieldEncoder", node_id="cnn", stage_id="train",
        runtime=NodeRuntimeResources.from_local_workspace("child", workspace))
    compiled = {"context": context, "repetitions": {"delivery_seed": 7}}
    event = {"kind": "completed", "number": 0, "value": 1.}
    search = SimpleNamespace(read=lambda: {"state": {"history": [event]}}, _candidate=lambda *args: object())
    monkeypatch.setattr(module, "open_seeded_search", lambda value: search)
    monkeypatch.setattr(module, "seeded_candidate_context", lambda *args: context)
    selected = dict(selected_candidate_number=0, delivery_seed=7, selected_trial=1,
        selected_receipt={"checkpoint": {}, "record": {"parameters": {"epochs": 2}, "best_val_loss": 1.}},
        selected_seed_identity="a" * 64, selection_value=1., objective="validation_standardized_mse",
        tie_break="earliest_proposal", candidates=[], identity="b" * 64, journal_sha256="c" * 64)
    calls = []

    def imported(identity, pending, source, target, *, expected):
        assert source is context and expected == {}
        assert target.runtime.local_workspace() == root / "trial-001"
        calls.append("import")

    def exported(target, *, _require_completed):
        assert _require_completed is True and calls == ["import"]
        artifacts = {}
        for key, name in (("base_card", "card.json"), ("report", "report.json")):
            path = target.runtime.local_workspace() / name
            io_path(path).write_text(json.dumps({"training": {}, "artifacts": {}}), encoding="utf-8")
            artifacts[key] = str(path)
        return NodeExecutionResult(artifacts=artifacts,
            outputs={"summary": {"resumed_from_epoch": 2, "best_val_loss": 1.}})

    monkeypatch.setattr(module, "import_tpe_checkpoint", imported)
    monkeypatch.setattr(module, "execute_cnn_field", exported)
    paths, artifacts = module._export_selected_seed(compiled, root, selected, _Deadline(30, None),
                                                   lambda: calls.append("final_recheck"))
    assert calls == ["import", "final_recheck"]
    assert paths == {"base_card": str(root / "card.json"), "report": str(root / "report.json")}
    for key, artifact in artifacts.items():
        assert artifact["path"] == Path(paths[key]).relative_to(workspace).as_posix()
        assert artifact["sha256"] == hashlib.sha256(io_path(paths[key]).read_bytes()).hexdigest()
    card = json.loads(io_path(paths["base_card"]).read_text(encoding="utf-8"))
    assert card["artifacts"]["report"] == paths["report"]
    assert card["training"]["hpo"]["test_used_for_selection"] is False
