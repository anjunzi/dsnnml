"""Internal order transport/epoch ownership; no public admission override."""

import json
from copy import deepcopy

import onnx  # noqa: F401 -- known Windows Python 3.8 native import order
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.domain.delivery import delivery_capability_for_profile
from dsnnml.domain.execution import GraphExecutionProfile, ProductionReadinessError
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.app import create_app
from dsnnml.service.joint_candidate_runtime import (
    joint_candidate_order_identity,
    prepare_joint_candidate_runtime,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeExecutionError, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner, JobContext
from dsnnml.service.stage_manifest import StageManifestStore, stage_fingerprint
from tests.service.test_joint_candidate_execution import context, progress, setup
from tests.service.test_joint_parent import file_bytes
from tests.service.test_joint_snapshot import joint_case  # noqa: F401
from tests.service.test_joint_training_contract import graph
from tests.service.test_temporal_candidate_data import source
from tests.training.test_joint_candidate import same_state


def order_for(recipe, ref):
    # ProductionOrder stores delivery options; resolved device belongs to Run.
    return {"order_id": "candidate-a", "name": "internal order",
        "requested_delivery_format": "onnx", "initialization_policy": "runtime_policy",
        "recipe_snapshot": deepcopy(recipe), "data_bindings": {"joint.training_data": ref.to_dict()},
        "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False}}


def draft(tmp_path):
    recipe = graph()
    recipe["nodes"][0]["parameters"]["incremental"] = {
        "parent_job_id": "parent", "checkpoint_sha256": "a" * 64,
        "model_sha256": "b" * 64, "reason": "controlled candidate"}
    ref, _ = source(tmp_path)
    return order_for(recipe, ref)


def job(root, order, source_id=""):
    root.mkdir(exist_ok=True)
    return JobContext(root.name, "cpu", root, root / "events.jsonl", root / "card.json",
        model_path=root / "onnx/blackbox_step.onnx", delivery_options=deepcopy(order["delivery_options"]),
        extra={"production_order": deepcopy(order), "model_graph": deepcopy(order["recipe_snapshot"]),
            "run_resume_sources": [(source_id, root.parent / source_id)] if source_id else [],
            "stage_restore_sources": [(source_id, root.parent / source_id / "stages")] if source_id else []})


def saved_failed(root, order):
    (root / "order.json").write_text(json.dumps(order), encoding="utf-8")
    (root / "status.json").write_text(json.dumps({"job_id": root.name,
        "order_id": order["order_id"], "status": "failed"}), encoding="utf-8")


def fingerprint(order):
    profile, ref, digest, parameters = joint_candidate_order_identity(order)
    return stage_fingerprint(profile, "JointTemporalField", inputs={"training_data": ref},
        execution_parameters=parameters, config_digest=digest)


def test_order_identity_is_readonly_and_distinct_from_ordinary(tmp_path):
    order = draft(tmp_path)
    before = deepcopy(order)
    ctx = job(tmp_path / "candidate", order)
    prepared = prepare_joint_candidate_runtime(ctx)
    assert order == before and ctx.extra["production_order"] == before
    assert "joint_training_id" not in prepared.metadata
    assert prepared.metadata["joint_candidate"]["candidate_id"] == order["order_id"]
    assert prepared.metadata["resume_source_run_id"] == ""
    assert not list(ctx.job_dir.iterdir())
    profile, ref, _, _ = joint_candidate_order_identity(order)
    capability = delivery_capability_for_profile(profile)
    assert capability.downloadable_formats == ("onnx",) and capability.planned_formats == ()
    ordinary = deepcopy(order["recipe_snapshot"])
    del ordinary["nodes"][0]["parameters"]["incremental"]
    model = ModelGraph.from_dict(ordinary)
    profile = GraphExecutionProfile.compile(model, ExecutionPlanner.build(model))
    assert fingerprint(order) != stage_fingerprint(profile, "JointTemporalField",
        inputs={"training_data": ref}, execution_parameters={})


@pytest.mark.parametrize("field", ["order_id", "reason", "parent_job_id", "model_sha256", "epochs", "version", "uri", "name"])
def test_identity_changes_for_every_pinned_order_field(tmp_path, field):
    order = draft(tmp_path)
    changed = deepcopy(order)
    params = changed["recipe_snapshot"]["nodes"][0]["parameters"]
    if field in {"order_id", "name"}:
        changed[field] += "-new"
    elif field in {"reason", "parent_job_id", "model_sha256"}:
        params["incremental"][field] = "c" * 64 if field == "model_sha256" else "changed"
    elif field == "epochs":
        params[field] += 1
    else:
        changed["data_bindings"]["joint.training_data"][field] += "-new"
    assert fingerprint(order) != fingerprint(changed)


@pytest.mark.parametrize("fault", ["device", "format", "fresh", "id", "options", "extra_binding", "missing_version", "graph", "context_device", "paths", "self_parent"])
def test_invalid_order_rejected_without_training_or_parent_read(tmp_path, fault):
    order = draft(tmp_path)
    if fault == "device":
        order["device"] = "cuda:0"
    elif fault == "format":
        order["requested_delivery_format"] = "fmu"
    elif fault == "fresh":
        order["initialization_policy"] = "fresh"
    elif fault == "id":
        order["order_id"] = "../other"
    elif fault == "options":
        order["delivery_options"]["onnx_simplify"] = True
    elif fault == "extra_binding":
        order["data_bindings"]["unknown.data"] = deepcopy(order["data_bindings"]["joint.training_data"])
    elif fault == "missing_version":
        del order["data_bindings"]["joint.training_data"]["metadata"]["dataset_version"]
    elif fault == "self_parent":
        order["recipe_snapshot"]["nodes"][0]["parameters"]["incremental"]["parent_job_id"] = "candidate"
    ctx = job(tmp_path / "candidate", order)
    if fault == "graph":
        ctx.extra["model_graph"]["nodes"][0]["parameters"]["epochs"] += 1
    elif fault == "context_device":
        ctx.device = "cuda:0"
    elif fault == "paths":
        ctx.card_path = tmp_path / "foreign.json"
    with pytest.raises(ValueError):
        prepare_joint_candidate_runtime(ctx)
    assert not list(ctx.job_dir.iterdir())


@pytest.mark.parametrize("fault", [None, "foreign_order", "succeeded", "status_id", "missing", "self", "parent", "multiple", "malformed", "stage_only", "stage_mismatch"])
def test_direct_retry_is_explicit_same_order_failed_sibling(tmp_path, fault):
    order = draft(tmp_path)
    first = job(tmp_path / "first", order)
    saved_failed(first.job_dir, order)
    ctx = job(tmp_path / "retry", order, "first")
    if fault == "foreign_order":
        saved_failed(first.job_dir, dict(order, order_id="other"))
    elif fault in {"succeeded", "status_id"}:
        (first.job_dir / "status.json").write_text(json.dumps({"job_id": "other" if fault == "status_id" else "first",
            "status": "succeeded" if fault == "succeeded" else "failed"}), encoding="utf-8")
    elif fault in {"missing", "self", "parent"}:
        name = {"missing": "missing", "self": "retry", "parent": "parent"}[fault]
        ctx.extra["run_resume_sources"] = [(name, tmp_path / name)]
    elif fault == "multiple":
        ctx.extra["run_resume_sources"] *= 2
    elif fault == "malformed":
        ctx.extra["run_resume_sources"] = [None]
    elif fault == "stage_only":
        ctx.extra["run_resume_sources"] = []
    elif fault == "stage_mismatch":
        ctx.extra["stage_restore_sources"] = [("ancestor", tmp_path / "ancestor/stages")]
    if fault is None:
        value = prepare_joint_candidate_runtime(ctx)
        assert value.metadata["resume_source_run_id"] == "first"
        assert value.config_digest == prepare_joint_candidate_runtime(first).config_digest
    else:
        with pytest.raises(ValueError):
            prepare_joint_candidate_runtime(ctx)
    assert not list(ctx.job_dir.iterdir())


def test_cancellation_and_public_gates_stay_closed(tmp_path):
    order = draft(tmp_path)
    ctx = job(tmp_path / "candidate", order)
    token = CancellationToken()
    token.request("cancel before preparation")
    ctx.cancellation_token = token
    with pytest.raises(CancellationRequested):
        prepare_joint_candidate_runtime(ctx)
    ctx.cancellation_token = None
    with pytest.raises(ProductionReadinessError):
        DefaultJobRunner(node_runners=NodeRunnerRegistry())(ctx)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        body = {key: value for key, value in order.items() if key not in {"order_id", "initialization_policy"}}
        assert client.post("/production-orders", json=body).status_code == 422
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("marker", ["both", "parameters_only", "runtime_only"])
def test_candidate_stage_cache_never_reads_local_lineage_or_global(tmp_path, marker, monkeypatch):
    order = draft(tmp_path)
    from dsnnml.domain.artifacts import ArtifactRef

    ctx = context(tmp_path / "candidate", order["recipe_snapshot"],
        ArtifactRef.from_value(order["data_bindings"]["joint.training_data"]))
    if marker == "parameters_only":
        del ctx.runtime.metadata["joint_candidate"]
    elif marker == "runtime_only":
        del ctx.envelope.parameters["incremental"]
    store = StageManifestStore(tmp_path / "candidate/stages")
    monkeypatch.setattr(store, "_restore_from_path", lambda *a, **k: pytest.fail("candidate attempted stage cache lookup"))
    assert store.restore(ctx) is None


def test_internal_order_executes_and_direct_retries_final_epoch(tmp_path, joint_case, monkeypatch):  # noqa: F811
    import dsnnml.service.joint_candidate_execution as module

    parent, recipe, ref = setup(tmp_path, joint_case[2])
    order = order_for(recipe, ref)
    before = file_bytes(parent)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("JointTemporalField", module.execute_joint_candidate))
    runner = DefaultJobRunner(node_runners=registry)
    baseline = runner._run_joint_candidate_order(job(tmp_path / "baseline", order))
    stage = StageManifestStore(tmp_path / "baseline/stages").list()[0]
    expected = torch.load(stage["artifacts"]["checkpoint"], map_location="cpu", weights_only=True)
    original = module._deliver
    monkeypatch.setattr(module, "_deliver", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("controlled delivery failure")))
    for name, source_id in (("first", ""), ("second", "first")):
        ctx = job(tmp_path / name, order, source_id)
        with pytest.raises(NodeExecutionError, match="controlled delivery failure"):
            runner._run_joint_candidate_order(ctx)
        saved_failed(ctx.job_dir, order)
        assert progress(ctx.job_dir)[3]["owner_run_id"] == name
    monkeypatch.setattr(module, "_deliver", original)
    # A final checkpoint retry must not perform another optimizer update.
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("repeated optimizer update"))
    ctx = job(tmp_path / "third", order, "second")
    result = runner._run_joint_candidate_order(ctx)
    assert result["resumed_from_epoch"] == 2 and result["resume_source_job_id"] == "second"
    assert result["delivery_capability"]["downloadable_formats"] == ["onnx"]
    stages = StageManifestStore(ctx.job_dir / "stages").list()
    assert stages[0]["cache_reusable"] is False
    assert stage["execution_fingerprint"] == stages[0]["execution_fingerprint"] == fingerprint(order)
    actual = torch.load(stages[0]["artifacts"]["checkpoint"], map_location="cpu", weights_only=True)
    same_state(expected["state_dict"], actual["state_dict"])
    assert actual["history"] == expected["history"]
    card = json.loads(ctx.card_path.read_text(encoding="utf-8"))
    assert card["model_contract"]["model_graph"] == result["model_graph"]
    assert card["job_id"] == "third" and card["training"]["resumed_from_epoch"] == 2
    assert baseline["incremental"]["auto_publish"] is False
    assert before == file_bytes(parent)
    # Same-Run re-entry revalidates and recovers its own final epoch, not cache.
    repeated = runner._run_joint_candidate_order(ctx)
    assert repeated["resumed_from_epoch"] == 2 and repeated["resume_source_job_id"] == "third"
    assert StageManifestStore(ctx.job_dir / "stages").list()[0]["cache_validation"]["reason"] == "joint_candidate_requires_owned_epoch_execution"
    (parent / "status.json").write_text(json.dumps({"job_id": "parent", "status": "failed"}), encoding="utf-8")
    with pytest.raises(NodeExecutionError, match="successful Run"):
        runner._run_joint_candidate_order(ctx)


def test_internal_order_production_spawn_and_missing_epoch_rejection(tmp_path, joint_case):  # noqa: F811
    parent, recipe, ref = setup(tmp_path, joint_case[2])
    order = order_for(recipe, ref)
    before = file_bytes(parent)
    ctx = job(tmp_path / "spawned", order)
    ctx.model_path = None  # The standard owned ONNX path remains the default.
    runner = DefaultJobRunner()
    result = runner._run_joint_candidate_order(ctx)
    manifest = StageManifestStore(ctx.job_dir / "stages").list()[0]
    assert manifest["execution_runtime"]["executor"] == "node_process"
    assert result["resumed_from_epoch"] == 0
    assert manifest["execution_fingerprint"] == fingerprint(order)
    empty = job(tmp_path / "empty", order)
    saved_failed(empty.job_dir, order)
    with pytest.raises(NodeExecutionError, match="integrity|direct source checkpoint"):
        runner._run_joint_candidate_order(job(tmp_path / "retry", order, "empty"))
    assert not list((tmp_path / "retry/checkpoints").rglob("*.pt"))
    assert before == file_bytes(parent)
