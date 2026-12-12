"""Actual temporal node execution must retain its admitted direct checkpoint."""

import hashlib
import json
import os
import shutil
from copy import deepcopy
from dataclasses import replace

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service.node_runner import (
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRuntimeResources,
)
from dsnnml.service.temporal_checkpoint_validation import inspect_worker_body, inspection_body
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_checkpoint_validation import completed
from tests.service.test_temporal_field_execution import run


def destination(context, path, claim=None):
    upstream = context.inputs["coefficients"]
    copied = path / "projection.pt"
    shutil.copyfile(upstream.local_path(), copied)
    metadata = {**context.runtime.metadata, "resume_source_run_id": context.runtime.run_id}
    if claim is not None:
        metadata["s3_temporal_checkpoint_claim"] = claim
    envelope = replace(context.envelope, inputs={"coefficients": replace(upstream, uri=copied.as_uri())})
    return NodeExecutionRequest(request_id="strict-temporal-retry", envelope=envelope,
        runtime=NodeRuntimeResources.from_local_workspace(path.name, path, device="cpu", metadata=metadata))


def test_explicit_strict_source_requires_admitted_checkpoint_observation(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    context = completed(root)
    target = tmp_path / "target"
    target.mkdir()
    before = snapshot(root)
    with pytest.raises(NodeExecutionError, match="checkpoint observation"):
        run(destination(context, target))
    assert snapshot(root) == before
    assert not (target / "events.jsonl").exists()
    assert not list(target.rglob("*-resume.json"))


def test_completed_direct_checkpoint_is_preserved_in_new_progress(tmp_path):
    import torch

    root = tmp_path / "source"
    root.mkdir()
    context = completed(root)
    observed = inspect_worker_body(inspection_body(context))
    before = snapshot(root)
    target = tmp_path / "target"
    target.mkdir()
    result = run(destination(context, target, observed))
    progress = result.output_artifacts["predicted_coefficients"].metadata["ordinary_progress"]
    assert progress["resumed_from_epoch"] == 2 and progress["resume_source_job_id"] == "source"
    payload = torch.load(next((target / "checkpoints/in_progress").glob("*.pt")), map_location="cpu", weights_only=True)
    assert payload["s3_temporal_checkpoint"]["source_checkpoint"] == observed
    assert snapshot(root) == before


def test_admitted_pointer_change_is_refused_by_executor_before_training(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    context = completed(root)
    observed = inspect_worker_body(inspection_body(context))
    pointer = next((root / "checkpoints/in_progress").glob("*-resume.json"))
    pointer.write_bytes(pointer.read_bytes() + b" ")
    before = snapshot(root)
    target = tmp_path / "target"
    target.mkdir()
    with pytest.raises(NodeExecutionError, match="checkpoint observation"):
        run(destination(context, target, observed))
    assert snapshot(root) == before
    assert not (target / "events.jsonl").exists()
    assert not list(target.rglob("*-resume.json"))


def test_three_generations_and_own_progress_keep_admitted_parent_identity(tmp_path):
    import torch

    root = tmp_path / "source"
    root.mkdir()
    context = completed(root)
    preserved = {"source": snapshot(root)}
    for name in ("middle", "final"):
        observed = inspect_worker_body(inspection_body(context))
        target = tmp_path / name
        target.mkdir()
        node = destination(context, target, observed)
        run(node)
        context = replace(context, runtime=node.runtime, envelope=node.envelope, inputs=node.envelope.inputs)
        report = inspect_worker_body(inspection_body(context))
        assert report["run_id"] == name and report["completed_epoch"] == 2
        # Re-entry must use this Run's progress while retaining its admitted parent.
        result = run(node)
        progress = result.output_artifacts["predicted_coefficients"].metadata["ordinary_progress"]
        assert progress["resume_source_job_id"] == name and progress["resumed_from_epoch"] == 2
        payload = torch.load(next((target / "checkpoints/in_progress").glob("*.pt")), map_location="cpu", weights_only=True)
        assert payload["s3_temporal_checkpoint"]["source_checkpoint"] == observed
        assert all(snapshot(tmp_path / source_id) == files for source_id, files in preserved.items())
        preserved[name] = snapshot(target)


def test_source_change_after_new_progress_commit_is_not_success(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    context = completed(root)
    observed = inspect_worker_body(inspection_body(context))
    pointer = next((root / "checkpoints/in_progress").glob("*-resume.json"))
    target = tmp_path / "target"
    target.mkdir()
    node = destination(context, target, observed)
    original, injected = os.replace, []

    def changed_after_commit(src, dst, *args, **kwargs):
        result = original(src, dst, *args, **kwargs)
        if str(dst).endswith("-resume.json") and not injected:
            injected.append(True)
            pointer.write_bytes(pointer.read_bytes() + b" ")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", changed_after_commit)
        with pytest.raises(NodeExecutionError, match="checkpoint observation"):
            run(node)
    assert injected
    assert list(target.rglob("*-resume.json")), "retain newly committed partial progress"


def test_own_progress_must_pass_the_same_strict_envelope_as_source(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    context = completed(root)
    observed = inspect_worker_body(inspection_body(context))
    target = tmp_path / "target"
    target.mkdir()
    node = destination(context, target, observed)
    run(node)
    pointer = next((target / "checkpoints/in_progress").glob("*-resume.json"))
    manifest = json.loads(pointer.read_text("utf-8"))
    manifest["unexpected_progress_contract"] = True
    pointer.write_text(json.dumps(manifest), encoding="utf-8")
    before = snapshot(target)
    with pytest.raises(NodeExecutionError):
        run(node)
    assert snapshot(target) == before


@pytest.mark.parametrize("fault", ["run_id", "training_id", "node_id", "execution_fingerprint",
    "source_identity", "basis_identity", "request_sha256", "recovery_authorized", "completed_epoch", "fresh"])
def test_executor_refuses_invalid_admitted_source_identity(tmp_path, fault, monkeypatch):
    import torch

    from dsnnml.service import temporal_ordinary_training

    root = tmp_path / "source"
    root.mkdir()
    context = completed(root)
    observed = inspect_worker_body(inspection_body(context))
    target = tmp_path / "target"
    target.mkdir()
    before = snapshot(root)
    if fault != "fresh":
        observed[fault] = {"recovery_authorized": 0, "completed_epoch": True}.get(fault, "foreign")
    node = destination(context, target, observed)
    if fault == "fresh":
        node = replace(node, runtime=replace(node.runtime, metadata={**node.runtime.metadata, "resume_source_run_id": ""}))
    target_before = snapshot(target)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid source must fail before checkpoint creation or training")

    monkeypatch.setattr(temporal_ordinary_training, "RunCheckpointStore", forbidden)
    monkeypatch.setattr(temporal_ordinary_training, "train_temporal_coefficients", forbidden)
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
    # A different physical Run requires the existing trusted import gate before
    # checkpoint observation; a direct fixture cannot supply that authority.
    message = ("trained import selection requires its owned active Run"
               if fault in {"run_id", "fresh"} else "checkpoint observation")
    with pytest.raises(NodeExecutionError, match=message):
        run(node)
    assert snapshot(root) == before
    assert snapshot(target) == target_before
    assert not (target / "events.jsonl").exists()
    assert not list(target.rglob("*-resume.json"))


@pytest.mark.parametrize("fault", ["missing_parent", "parent_digest", "grant_type", "run_id", "extra_payload"])
def test_own_resigned_progress_cannot_erase_or_replace_its_parent(tmp_path, fault):
    import torch

    root = tmp_path / "source"
    root.mkdir()
    context = completed(root)
    observed = inspect_worker_body(inspection_body(context))
    target = tmp_path / "target"
    target.mkdir()
    node = destination(context, target, observed)
    run(node)
    pointer = next((target / "checkpoints/in_progress").glob("*-resume.json"))
    manifest = json.loads(pointer.read_text("utf-8"))
    path = pointer.parent / manifest["checkpoint_file"]
    payload = torch.load(path, map_location="cpu", weights_only=True)
    stamp = payload["s3_temporal_checkpoint"]
    if fault == "missing_parent":
        stamp.pop("source_checkpoint")
    elif fault == "parent_digest":
        stamp["source_checkpoint"]["manifest_sha256"] = "0" * 64
    elif fault == "grant_type":
        stamp["source_checkpoint"]["recovery_authorized"] = 0
    elif fault == "run_id":
        stamp["run_id"] = "source"
    else:
        payload["unexpected_state"] = deepcopy(stamp)
    torch.save(payload, path)
    manifest.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), size_bytes=path.stat().st_size)
    pointer.write_text(json.dumps(manifest), encoding="utf-8")
    before, original = snapshot(target), snapshot(root)
    with pytest.raises(NodeExecutionError):
        run(node)
    assert snapshot(target) == before and snapshot(root) == original


def test_valid_but_older_own_state_cannot_repeat_admitted_parent_updates(tmp_path, monkeypatch):
    import torch

    root = tmp_path / "source"
    root.mkdir()
    context = completed(root, monkeypatch=monkeypatch)
    pointer = next((root / "checkpoints/in_progress").glob("*-resume.json"))
    earlier = torch.load(pointer.parent / json.loads(pointer.read_text("utf-8"))["checkpoint_file"],
                         map_location="cpu", weights_only=True)["ordinary_state"]
    assert earlier["completed_epoch"] == 1
    run(NodeExecutionRequest(request_id="finish-source", envelope=context.envelope, runtime=context.runtime))
    observed = inspect_worker_body(inspection_body(context))
    assert observed["completed_epoch"] == 2
    target = tmp_path / "target"
    target.mkdir()
    node = destination(context, target, observed)
    run(node)
    pointer = next((target / "checkpoints/in_progress").glob("*-resume.json"))
    manifest = json.loads(pointer.read_text("utf-8"))
    path = pointer.parent / manifest["checkpoint_file"]
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload.update(ordinary_state=earlier, completed_epoch=1)
    torch.save(payload, path)
    manifest.update(completed_epoch=1, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), size_bytes=path.stat().st_size)
    pointer.write_text(json.dumps(manifest), encoding="utf-8")
    before, original = snapshot(target), snapshot(root)
    with pytest.raises(NodeExecutionError, match="progress.*backwards"):
        run(node)
    assert snapshot(target) == before and snapshot(root) == original
