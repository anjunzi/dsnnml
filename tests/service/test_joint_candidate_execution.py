"""Internal inline candidate Run acceptance, not public API/worker admission."""

import hashlib
import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import onnx  # noqa: F401 -- preserve known Windows native import order
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.joint_candidate_execution import execute_joint_candidate
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionContext,
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeRunnerRegistry,
    NodeRuntimeResources,
)
from dsnnml.service.stage_manifest import StageManifestStore
from dsnnml.training.joint_candidate_identity import FROZEN_NORMALIZATION
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_joint_parent import file_bytes, fixture_files
from tests.service.test_joint_snapshot import joint_case  # noqa: F401
from tests.service.test_temporal_candidate_data import source
from tests.training.test_joint_candidate import same_state

FP = "c" * 64


def setup(tmp_path, payload):
    parent, _, _, recipe = fixture_files(tmp_path, payload)
    folder = tmp_path / "data"
    folder.mkdir()
    ref, _ = source(folder)
    path = ref.local_path()
    with np.load(path) as archive:
        times, fields = archive["times"], archive["snapshots"] + np.float32(.2)
    np.savez(path, times=times, snapshots=fields)
    ref = ArtifactRef.from_local_file("candidate-data", path, kind="dataset", format="npz", metadata=ref.metadata)
    recipe["nodes"][0]["parameters"].update(epochs=2, batch_size=7)
    return parent, recipe, ref


def context(root, recipe, ref, *, source_id="", candidate_id="candidate-a", device="cpu", token=None):
    root.mkdir(exist_ok=True)
    node = recipe["nodes"][0]
    envelope = NodeExecutionEnvelope(graph_id=recipe["graph_id"], component=node["component"],
        node_id=node["node_id"], stage_id="joint", input_ports=("training_data",), output_ports=("predictions",),
        inputs={"training_data": ref}, parameters=deepcopy(node["parameters"]), execution_fingerprint=FP)
    runtime = NodeRuntimeResources.from_local_workspace(root.name, root, device=device, metadata={
        "execution_shape": "joint_temporal_v1", "resume_source_run_id": source_id,
        "joint_candidate": {"candidate_id": candidate_id, "recipe": deepcopy(recipe)}})
    return NodeExecutionContext(component=node["component"], node_id=node["node_id"], stage_id="joint",
        inputs=dict(envelope.inputs), execution_fingerprint=FP, envelope=envelope, runtime=runtime, cancellation_token=token)


def progress(root):
    manifest_path, = (root / "checkpoints/in_progress").glob("*-resume.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    path = manifest_path.parent / manifest["checkpoint_file"]
    return manifest_path, manifest, path, torch.load(path, map_location="cpu", weights_only=True)


def rewrite_progress(root, edit):
    manifest_path, manifest, path, payload = progress(root)
    edit(payload)
    torch.save(payload, path)
    manifest.update(size_bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_inline_stage_delivers_candidate_card_and_owned_progress(tmp_path, joint_case, monkeypatch):  # noqa: F811
    parent, recipe, ref = setup(tmp_path, joint_case[2])
    before = file_bytes(parent)
    monkeypatch.setattr(type(joint_case[1].model.pod), "fit", lambda *a, **k: pytest.fail("POD refit"))
    monkeypatch.setattr(RunCheckpointStore, "restore", lambda *a, **k: pytest.fail("global restore lookup"))
    ctx = context(tmp_path / "first", recipe, ref)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("JointTemporalField", execute_joint_candidate))
    stages = StageManifestStore(tmp_path / "first/stages")
    result = registry.execute_request(NodeExecutionRequest(request_id="candidate-run", envelope=ctx.envelope,
        runtime=ctx.runtime), observer=stages)
    summary = result.outputs["summary"]
    assert summary["resumed_from_epoch"] == 0 and summary["resume_source_job_id"] == ""
    assert summary["incremental"]["auto_publish"] is False
    assert summary["evaluation"]["sample_count"] == 3
    predictions = result.output_artifacts["predictions"]
    assert predictions.metadata["execution_shape"] == "joint_temporal_v1"
    assert predictions.artifact_id == "first:joint:predictions"
    card = json.loads((tmp_path / "first/card.json").read_text(encoding="utf-8"))
    assert card["training"]["resume_supported"] and card["training"]["mode"] == "joint"
    assert card["normalization"]["policy"] == FROZEN_NORMALIZATION
    assert card["normalization"]["fit_split"] == "parent_train"
    assert card["normalization"]["source_identity"] == joint_case[1].source_identity
    assert progress(tmp_path / "first")[3]["owner_run_id"] == "first"
    assert len(stages.list()) == 1
    assert before == file_bytes(parent)


@pytest.mark.parametrize("failpoint", ["epoch", "native", "export"])
def test_failure_retry_and_retry_of_retry_match_uninterrupted(tmp_path, joint_case, monkeypatch, failpoint):  # noqa: F811
    import dsnnml.service.joint_candidate_execution as module

    parent, recipe, ref = setup(tmp_path, joint_case[2])
    baseline = execute_joint_candidate(context(tmp_path / "baseline", recipe, ref))
    expected = torch.load(baseline.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    before = file_bytes(parent)
    original_save, original_native, original_deliver = RunCheckpointStore.save, module.save_joint_candidate, module._deliver

    def stop_save(store, *args, **kwargs):
        original_save(store, *args, **kwargs)
        raise RuntimeError("injected durable epoch failure")

    def stop(*args, **kwargs):
        raise RuntimeError("injected delivery failure")

    if failpoint == "epoch":
        monkeypatch.setattr(RunCheckpointStore, "save", stop_save)
    elif failpoint == "native":
        monkeypatch.setattr(module, "save_joint_candidate", stop)
    else:
        monkeypatch.setattr(module, "_deliver", stop)
    for run, source_id in (("first", ""), ("second", "first")):
        with pytest.raises(RuntimeError, match="injected"):
            execute_joint_candidate(context(tmp_path / run, recipe, ref, source_id=source_id))
        assert progress(tmp_path / run)[3]["owner_run_id"] == run
        assert not (tmp_path / run / "card.json").exists()
    monkeypatch.setattr(RunCheckpointStore, "save", original_save)
    monkeypatch.setattr(module, "save_joint_candidate", original_native)
    monkeypatch.setattr(module, "_deliver", original_deliver)
    actual = execute_joint_candidate(context(tmp_path / "third", recipe, ref, source_id="second"))
    snapshot = torch.load(actual.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    assert actual.outputs["summary"]["resumed_from_epoch"] == (1 if failpoint == "epoch" else 2)
    assert actual.outputs["summary"]["resume_source_job_id"] == "second"
    assert snapshot["history"] == expected["history"] and snapshot["pod_report"] == expected["pod_report"]
    same_state(snapshot["state_dict"], expected["state_dict"])
    assert progress(tmp_path / "third")[3]["owner_run_id"] == "third"
    assert before == file_bytes(parent)


@pytest.mark.parametrize("fault", ["bytes", "owner", "binding", "epoch", "ordinary", "adam_decoder",
    "missing", "orphan", "foreign_candidate", "recipe", "data_version"])
def test_corrupt_or_foreign_progress_never_restarts(tmp_path, joint_case, monkeypatch, fault):  # noqa: F811
    parent, recipe, ref = setup(tmp_path, joint_case[2])
    execute_joint_candidate(context(tmp_path / "first", recipe, ref))
    manifest_path, _, path, _ = progress(tmp_path / "first")
    if fault == "bytes":
        path.write_bytes(b"corrupt")
    elif fault in {"missing", "orphan"}:
        manifest_path.unlink()
        if fault == "missing":
            path.unlink()
    elif fault == "recipe":
        recipe["nodes"][0]["parameters"]["seed"] += 1
    elif fault == "data_version":
        ref = replace(ref, metadata={**ref.metadata, "dataset_version": "v2"})
    elif fault != "foreign_candidate":
        def edit(payload):
            if fault == "owner":
                payload["owner_run_id"] = "other"
            elif fault == "binding":
                payload["binding"] = "a" * 64
            elif fault == "epoch":
                payload["joint_candidate_state"]["completed_epoch"] = 1
            elif fault == "ordinary":
                payload["joint_candidate_state"]["schema"] = "joint-temporal-progress-v1"
            else:
                state = payload["joint_candidate_state"]["optimizer_state_dict"]["state"]
                del state[max(state)]
        rewrite_progress(tmp_path / "first", edit)
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("unexpected optimization"))
    with pytest.raises(ValueError):
        execute_joint_candidate(context(tmp_path / "retry", recipe, ref, source_id="first",
            candidate_id="other" if fault == "foreign_candidate" else "candidate-a"))
    assert not (tmp_path / "retry/card.json").exists()


def test_local_valid_progress_wins_but_local_corruption_does_not_fall_back(tmp_path, joint_case, monkeypatch):  # noqa: F811
    _, recipe, ref = setup(tmp_path, joint_case[2])
    execute_joint_candidate(context(tmp_path / "first", recipe, ref))
    execute_joint_candidate(context(tmp_path / "second", recipe, ref, source_id="first"))
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("final epoch repeated"))
    result = execute_joint_candidate(context(tmp_path / "second", recipe, ref, source_id="first"))
    assert result.outputs["summary"]["resume_source_job_id"] == "second"
    progress(tmp_path / "second")[2].write_bytes(b"corrupt local")
    with pytest.raises(ValueError, match="integrity"):
        execute_joint_candidate(context(tmp_path / "second", recipe, ref, source_id="first"))


@pytest.mark.parametrize("fault", ["parent_as_retry", "self_as_retry", "traversal", "device", "candidate_id",
    "component", "stage", "node", "parameters", "shape", "fingerprint", "workspace"])
def test_runtime_gate_rejects_before_training(tmp_path, joint_case, monkeypatch, fault):  # noqa: F811
    import dsnnml.service.joint_candidate_execution as module

    _, recipe, ref = setup(tmp_path, joint_case[2])
    ctx = context(tmp_path / "first", recipe, ref)
    if fault in {"parent_as_retry", "self_as_retry", "traversal"}:
        ctx.runtime.metadata["resume_source_run_id"] = {
            "parent_as_retry": "parent", "self_as_retry": "first", "traversal": "../escape"}[fault]
    elif fault == "device":
        ctx.runtime = replace(ctx.runtime, device="cuda:0")
    elif fault == "candidate_id":
        ctx.runtime.metadata["joint_candidate"]["candidate_id"] = "../wrong"
    elif fault in {"component", "stage", "node"}:
        setattr(ctx, {"component": "component", "stage": "stage_id", "node": "node_id"}[fault], "wrong")
    elif fault == "parameters":
        ctx.envelope = replace(ctx.envelope, parameters={})
    elif fault == "shape":
        ctx.runtime.metadata["execution_shape"] = "same_grid_temporal_v1"
    elif fault == "fingerprint":
        ctx.execution_fingerprint = "d" * 64
    else:
        ctx.runtime = replace(ctx.runtime, run_id="other")
    monkeypatch.setattr(module, "read_joint_parent", lambda *a, **k: pytest.fail("invalid runtime read parent"))
    with pytest.raises(ValueError):
        execute_joint_candidate(ctx)
    assert not (tmp_path / "first/checkpoints").exists()


@pytest.mark.parametrize("point", ["joint_candidate_train_batch", "joint_candidate_epoch_complete",
    "joint_candidate_checkpoint_read"])
def test_cancel_keeps_parent_and_completed_progress(tmp_path, joint_case, point):  # noqa: F811
    parent, recipe, ref = setup(tmp_path, joint_case[2])
    if point == "joint_candidate_checkpoint_read":
        execute_joint_candidate(context(tmp_path / "first", recipe, ref))
    before, rng = file_bytes(parent), torch.get_rng_state().clone()

    class Token:
        def raise_if_requested(self, actual):
            if actual == point:
                raise CancellationRequested("test cancellation", actual)

    with pytest.raises(CancellationRequested):
        execute_joint_candidate(context(tmp_path / "first", recipe, ref, token=Token()))
    assert before == file_bytes(parent) and torch.equal(rng, torch.get_rng_state())
    if point != "joint_candidate_train_batch":
        assert progress(tmp_path / "first")[3]["owner_run_id"] == "first"


@pytest.mark.parametrize("target", ["parent", "data"])
def test_changes_during_training_reject_before_native_card(tmp_path, joint_case, monkeypatch, target):  # noqa: F811
    import dsnnml.service.joint_candidate_execution as module

    parent, recipe, ref = setup(tmp_path, joint_case[2])
    original = module.fit_joint_candidate

    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        path = parent / "joint/joint.pt" if target == "parent" else ref.local_path()
        path.write_bytes(path.read_bytes() + b"changed")
        return result

    monkeypatch.setattr(module, "fit_joint_candidate", changed)
    with pytest.raises(ValueError):
        execute_joint_candidate(context(tmp_path / "first", recipe, ref))
    assert not (tmp_path / "first/card.json").exists()
    assert not list((tmp_path / "first").rglob("joint-candidate.pt"))


def test_missing_direct_source_does_not_search_ancestor_or_global_index(tmp_path, joint_case, monkeypatch):  # noqa: F811
    from dsnnml.service.checkpoint_index import CheckpointIndex

    _, recipe, ref = setup(tmp_path, joint_case[2])
    execute_joint_candidate(context(tmp_path / "ancestor", recipe, ref))
    direct = tmp_path / "direct"
    direct.mkdir()
    (direct / "order.json").write_text(json.dumps({"retry_of_job_id": "ancestor"}), encoding="utf-8")
    monkeypatch.setattr(CheckpointIndex, "epoch_candidates", lambda *a, **k: pytest.fail("global index lookup"))
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("unexpected new training"))
    with pytest.raises(ValueError, match="integrity"):
        execute_joint_candidate(context(tmp_path / "third", recipe, ref, source_id="direct"))
    assert not (tmp_path / "third/card.json").exists()


def test_progress_size_budget_rejects_before_optimizer(tmp_path, joint_case, monkeypatch):  # noqa: F811
    import dsnnml.service.joint_candidate_execution as module

    _, recipe, ref = setup(tmp_path, joint_case[2])
    monkeypatch.setattr(module, "MAX_SNAPSHOT_BYTES", 1)
    monkeypatch.setattr(torch.optim.Adam, "__init__", lambda *a, **k: pytest.fail("optimizer constructed"))
    with pytest.raises(ValueError, match="serialization budget"):
        execute_joint_candidate(context(tmp_path / "first", recipe, ref))
    assert not (tmp_path / "first/checkpoints").exists()


def test_missing_pointer_with_local_orphan_does_not_restart(tmp_path, joint_case, monkeypatch):  # noqa: F811
    _, recipe, ref = setup(tmp_path, joint_case[2])
    execute_joint_candidate(context(tmp_path / "first", recipe, ref))
    progress(tmp_path / "first")[0].unlink()
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("orphan silently ignored"))
    with pytest.raises(ValueError, match="orphan"):
        execute_joint_candidate(context(tmp_path / "first", recipe, ref))
