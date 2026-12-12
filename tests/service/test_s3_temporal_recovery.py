"""S3 strict-resume prerequisites at the existing temporal node executor seam.

These internal fixtures do not grant S3 HTTP admission or a stopped-Run proof.
"""

import hashlib
import json
import os
import shutil
from dataclasses import replace

import onnx  # noqa: F401 -- qualified native import order; isort: skip

import pytest

from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionError
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_field_execution import request, run, source


def observation(node):
    from dsnnml.service.temporal_checkpoint_validation import inspect_worker_body, inspection_body

    context = NodeExecutionContext(component=node.envelope.component, node_id=node.envelope.node_id,
        stage_id=node.envelope.stage_id, inputs=node.envelope.inputs,
        execution_fingerprint=node.envelope.execution_fingerprint, envelope=node.envelope, runtime=node.runtime)
    return inspect_worker_body(inspection_body(context))


def test_strict_temporal_missing_direct_epoch_cannot_start_new_training(tmp_path):
    source_root = tmp_path / "source"
    source_root.mkdir()
    (source_root / "partial.txt").write_text("synthetic failed source; preserve", encoding="utf-8")
    before = snapshot(source_root)
    target = tmp_path / "target"
    target.mkdir()
    data = source(target)
    pod = run(request(target, data, "PODReducer")).output_artifacts["coefficients"]
    node = request(target, data, "LSTMBlackbox", pod)
    node = replace(node, runtime=replace(node.runtime, run_id="target", metadata={
        **node.runtime.metadata, "temporal_training_id": "synthetic-temporal-order",
        "resume_source_run_id": "source", "s3_strict_resume": True,
    }))
    with pytest.raises(NodeExecutionError, match="checkpoint observation"):
        run(node)
    assert not list((target / "checkpoints/in_progress").rglob("*"))
    assert not (target / "events.jsonl").exists()
    assert snapshot(source_root) == before


def test_strict_temporal_batch_checkpoint_rebinds_each_generation_without_changing_sources(tmp_path, monkeypatch):
    import torch

    source_root = tmp_path / "source"
    source_root.mkdir()
    data = source(source_root)
    pod = run(request(source_root, data, "PODReducer")).output_artifacts["coefficients"]
    original = os.replace
    preserved = {}
    parent_observation = None
    for run_id, parent in (("source", ""), ("middle", "source"), ("final", "middle")):
        workspace = tmp_path / run_id
        if run_id != "source":
            workspace.mkdir()
            copied = workspace / "projection.pt"
            shutil.copyfile(pod.local_path(), copied)
            upstream = replace(pod, uri=copied.as_uri())
        else:
            upstream = pod
        node = request(workspace, data, "LSTMBlackbox", upstream)
        node = replace(node, envelope=replace(node.envelope, parameters={
            **node.envelope.parameters, "checkpoint_interval_batches": 1,
        }), runtime=replace(node.runtime, run_id=run_id, metadata={
            **node.runtime.metadata, "temporal_training_id": "synthetic-temporal-order",
            "resume_source_run_id": parent, "s3_strict_resume": True,
            **({"s3_temporal_checkpoint_claim": parent_observation} if parent else {}),
        }))
        injected = []

        def stopped_after_commit(src, dst, *args, **kwargs):
            result = original(src, dst, *args, **kwargs)
            if str(dst).endswith("-resume.json") and not injected:
                injected.append(True)
                raise OSError("synthetic stopped after durable batch checkpoint")
            return result

        if run_id != "final":
            with monkeypatch.context() as patch:
                patch.setattr(os, "replace", stopped_after_commit)
                with pytest.raises(NodeExecutionError, match="synthetic stopped"):
                    run(node)
            assert injected
        else:
            result = run(node)
            progress = result.output_artifacts["predicted_coefficients"].metadata["ordinary_progress"]
            assert progress["resumed_from_batch"] == 1 and progress["resume_source_job_id"] == "middle"
        saved = torch.load(next((workspace / "checkpoints/in_progress").glob("*.pt")),
                           map_location="cpu", weights_only=True)
        assert saved["s3_temporal_checkpoint"] == {
            "contract": "s3-temporal-checkpoint-v1", "run_id": run_id, "training_id": "synthetic-temporal-order",
            **({"source_checkpoint": parent_observation} if parent else {}),
        }
        if run_id != "final":
            assert saved["completed_epoch"] == 0 and saved["completed_batches"] == 1
        assert all(snapshot(tmp_path / name) == recorded for name, recorded in preserved.items())
        preserved[run_id] = snapshot(workspace)
        parent_observation = observation(node)


@pytest.mark.parametrize("strict, source_id", [(True, ""), (False, "source")])
def test_fresh_and_existing_local_missing_source_policy_are_unchanged(tmp_path, strict, source_id):
    (tmp_path / "source").mkdir()
    target = tmp_path / "target"
    target.mkdir()
    data = source(target)
    pod = run(request(target, data, "PODReducer")).output_artifacts["coefficients"]
    node = request(target, data, "LSTMBlackbox", pod)
    metadata = {**node.runtime.metadata, "temporal_training_id": "synthetic-temporal-order",
                "resume_source_run_id": source_id}
    if strict:
        metadata["s3_strict_resume"] = True
    node = replace(node, runtime=replace(node.runtime, run_id="target", metadata=metadata))
    result = run(node)
    progress = result.output_artifacts["predicted_coefficients"].metadata["ordinary_progress"]
    assert progress["resumed_from_epoch"] == 0 and progress["resume_source_job_id"] == ""
    assert list((target / "checkpoints/in_progress").glob("*.pt"))


@pytest.mark.parametrize("fault", ["valid", "foreign", "unbound", "contract", "order", "run", "nan", "cache_missing", "cache_nan"])
def test_strict_temporal_complete_epoch_reuses_only_its_owned_direct_source(tmp_path, fault):
    import torch

    source_root = tmp_path / "source"
    source_root.mkdir()
    data = source(source_root)
    pod = run(request(source_root, data, "PODReducer")).output_artifacts["coefficients"]
    node = request(source_root, data, "LSTMBlackbox", pod)
    node = replace(node, runtime=replace(node.runtime, run_id="source", metadata={
        **node.runtime.metadata, "temporal_training_id": "synthetic-temporal-order", "s3_strict_resume": True,
    }))
    run(node, observer=StageManifestStore(source_root / "stages"))
    admitted = observation(node)
    if fault == "cache_missing":
        next((source_root / "checkpoints/in_progress").glob("*.pt")).unlink()
    elif fault not in {"valid", "foreign"}:
        path = next((source_root / "checkpoints/in_progress").glob("*.pt"))
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if fault == "unbound":
            payload.pop("s3_temporal_checkpoint")
        elif fault in {"nan", "cache_nan"}:
            tensor = next(value for name, value in payload["ordinary_state"]["model_state_dict"].items()
                          if name.startswith("network.") and value.is_floating_point())
            tensor.fill_(float("nan"))
        else:
            key = {"contract": "contract", "order": "training_id", "run": "run_id"}[fault]
            payload["s3_temporal_checkpoint"][key] = "foreign"
        torch.save(payload, path)
        manifest = next(path.parent.glob("*-resume.json"))
        raw = json.loads(manifest.read_text("utf-8"))
        raw.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), size_bytes=path.stat().st_size)
        manifest.write_text(json.dumps(raw), encoding="utf-8")
    before = snapshot(source_root)
    source_id = "source"
    if fault == "foreign":
        source_id = "foreign"
        shutil.copytree(source_root / "checkpoints", tmp_path / source_id / "checkpoints")
        copied_before = snapshot(tmp_path / source_id)
    state = (torch.load(next((source_root / "checkpoints/in_progress").glob("*.pt")),
                        map_location="cpu", weights_only=True)["ordinary_state"] if fault == "valid" else None)
    target = tmp_path / "target"
    target.mkdir()
    copied = target / "projection.pt"
    shutil.copyfile(pod.local_path(), copied)
    node = request(target, data, "LSTMBlackbox", replace(pod, uri=copied.as_uri()))
    node = replace(node, runtime=replace(node.runtime, run_id="target", metadata={
        **node.runtime.metadata, "temporal_training_id": "synthetic-temporal-order",
        "resume_source_run_id": source_id, "s3_strict_resume": True,
        "s3_temporal_checkpoint_claim": admitted,
    }))
    if fault != "valid":
        observer = (StageManifestStore(target / "stages", restore_sources=[("source", source_root / "stages")])
                    if fault in {"cache_missing", "cache_nan"} else None)
        with pytest.raises(NodeExecutionError):
            run(node, observer=observer)
        assert not list((target / "checkpoints/in_progress").rglob("*"))
        assert snapshot(source_root) == before
        if fault == "foreign":
            assert snapshot(tmp_path / source_id) == copied_before
        return
    result = run(node, observer=StageManifestStore(target / "stages", restore_sources=[("source", source_root / "stages")]))
    assert result.cache_hit is False, "inference stage cannot bypass full training state validation"
    progress = result.output_artifacts["predicted_coefficients"].metadata["ordinary_progress"]
    assert progress["resumed_from_epoch"] == 2 and progress["resume_source_job_id"] == "source"
    imported = torch.load(next((target / "checkpoints/in_progress").glob("*.pt")),
                          map_location="cpu", weights_only=True)["ordinary_state"]
    assert imported["completed_epoch"] == 2 and imported["history"] == state["history"]
    for name, value in state["model_state_dict"].items():
        torch.testing.assert_close(value, imported["model_state_dict"][name], rtol=0, atol=0)
    assert snapshot(source_root) == before
