"""Cheap cache-protocol tests; native FMU bytes are tested separately."""

import hashlib
import json
from pathlib import Path

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.fmu.reuse import descriptor
from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.service.node_runner import (
    NodeExecutionContext,
    NodeExecutionResult,
    NodeRuntimeResources,
)
from dsnnml.service.stage_manifest import StageManifestStore


def context(root):
    root.mkdir(parents=True, exist_ok=True)
    return NodeExecutionContext(component="CNNFieldEncoder", node_id="cnn", stage_id="train", execution_fingerprint="a" * 64,
        runtime=NodeRuntimeResources.from_local_workspace(root.name, root, metadata={"requested_delivery_format": "fmu"}))


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "source"
    store = StageManifestStore(root / "stages")
    ctx = context(root)
    artifacts = {}
    for name in ("model", "checkpoint", "fmu"):
        path = root / (name + ".bin")
        path.write_bytes(name.encode())
        artifacts[name] = str(path)
    path = root / "card.json"
    path.write_text(json.dumps({"job_id": "source", "subject_id": "source", "artifacts": {
        "onnx_step_model": artifacts["model"], "checkpoint": artifacts["checkpoint"], "event_log": str(root / "events.jsonl")}}))
    artifacts["base_card"] = str(path)
    report = {"sha256": hashlib.sha256(b"fmu").hexdigest(), "native_load_and_steps": "passed",
              "interface": {"model_sha256": hashlib.sha256(b"model").hexdigest()}}
    result = NodeExecutionResult(artifacts=artifacts, outputs={"summary": {"fmu_package": report}, "fmu_reuse": descriptor(ctx, report)})
    store.started(ctx)
    store.succeeded(ctx, result)
    return store, ctx


def test_import_rebinds_card_and_supports_second_hop(source, tmp_path):
    store, _ = source
    for name in ("second", "third"):
        ctx = context(tmp_path / name)
        target = StageManifestStore(tmp_path / name / "stages", [(store.root.parent.name, store.root)])
        imported = target.restore(ctx)
        assert imported is not None
        card = json.loads(Path(imported.artifacts["base_card"]).read_text())
        assert card["job_id"] == card["subject_id"] == name
        assert card["artifacts"]["checkpoint"] == imported.artifacts["checkpoint"]
        assert card["artifacts"]["event_log"] == str(tmp_path / name / "events.jsonl")
        assert target.restore(ctx) is not None
        store = target


@pytest.mark.parametrize("mutation", ["environment", "fingerprint", "package_hash", "model_hash", "status", "format", "missing_descriptor"])
def test_mismatch_never_imports(source, tmp_path, mutation):
    store, old = source
    path = store._path(old)
    manifest = json.loads(path.read_text())
    ctx = context(tmp_path / "target")
    if mutation == "environment":
        manifest["outputs"]["fmu_reuse"]["environment"]["python"] = "different"
    elif mutation == "fingerprint":
        ctx.execution_fingerprint = "b" * 64
    elif mutation == "package_hash":
        manifest["outputs"]["fmu_reuse"]["fmu_sha256"] = "0" * 64
    elif mutation == "model_hash":
        manifest["outputs"]["summary"]["fmu_package"]["interface"]["model_sha256"] = "0" * 64
    elif mutation == "status":
        manifest["status"] = "failed"
    elif mutation == "format":
        ctx.runtime.metadata["requested_delivery_format"] = "onnx"
    else:
        manifest["outputs"].pop("fmu_reuse")
    store._write(path, manifest)
    target = StageManifestStore(tmp_path / "target/stages", [("source", store.root)])
    assert target.restore(ctx) is None


def test_fmu_not_registered_for_unrelated_orders(source, tmp_path):
    store, ctx = source
    index = CheckpointIndex(tmp_path)
    assert index.register(store._path(ctx), store.list()[0]) is False


def test_cancel_before_import_does_not_commit(source, tmp_path):
    store, _ = source
    ctx = context(tmp_path / "target")
    ctx.cancellation_token = CancellationToken()
    ctx.cancellation_token.request("stop")
    target = StageManifestStore(tmp_path / "target/stages", [("source", store.root)])
    with pytest.raises(CancellationRequested):
        target.restore(ctx)
    assert target.list() == []
