"""Real ordinary CPU API parent -> internal candidate preparation/training."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.field_candidate_runtime import (
    field_order_identity,
    open_prepared_field_candidate,
)
from dsnnml.service.field_candidate_snapshot import save_field_candidate_snapshot
from dsnnml.service.parent_snapshot import _stage_snapshot_location
from dsnnml.training.field_candidate import fit_field_candidate
from tests.service.test_service_e2e import _wait_terminal


@pytest.fixture(scope="module")
def produced(tmp_path_factory):
    # The original fixture is function scoped, so materialize equivalent small
    # deterministic arrays directly without invoking another pytest fixture.
    root = tmp_path_factory.mktemp("field-runtime")
    from tests.service.test_field_surrogate_cancellation import _dataset

    source = _dataset(root / "parent.npz")
    recipe = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/recipes/field_surrogate_pod_lstm_rbf.yaml").read_text(encoding="utf-8"))
    recipe["nodes"][0]["parameters"].update(n_modes=2, hidden_dims=[4], seq_len=2, epochs=1, batch_size=8, dropout=0.)
    jobs = root / "jobs"
    with TestClient(create_app(jobs_dir=jobs, max_workers=1)) as client:
        response = client.post("/production-orders", json={"name": "CPU parent", "device": "cpu", "recipe_snapshot": recipe,
            "requested_delivery_format": "onnx", "data_bindings": {"surrogate.training_data": {
                "artifact_id": "parent-data", "uri": str(source), "kind": "dataset", "format": "npz", "version": "v1"}},
            "acceptance_criteria": [], "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False}})
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]
        info = _wait_terminal(client, job_id)
        assert info["status"] == "succeeded", info.get("error")
    parent = jobs / job_id
    order = json.loads((parent / "order.json").read_text(encoding="utf-8"))
    _, _, manifest = _stage_snapshot_location(parent, "FieldSurrogate", "checkpoint")
    records = manifest["artifact_integrity"]
    candidate = copy.deepcopy(order["recipe_snapshot"])
    candidate["nodes"][0]["parameters"].update(epochs=2, seed=7, incremental={"parent_job_id": job_id,
        "checkpoint_sha256": records["checkpoint"]["sha256"], "model_sha256": records["onnx_step_model"]["sha256"], "reason": "new observations"})
    with np.load(source) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["coarse_fields"][:28] += .05
    changed = root / "candidate.npz"
    np.savez(changed, **arrays)
    artifact = {"artifact_id": "candidate-data", "uri": str(changed), "kind": "dataset", "format": "npz",
        "checksum": "sha256:" + hashlib.sha256(changed.read_bytes()).hexdigest(), "metadata": {
            "dataset_version": "v2", "contract_id": "temporal-field-surrogate-v1", "condition_variables": ["condition_0", "condition_1"],
            "field_variables": ["field_0"]}}
    return jobs / "candidate", candidate, artifact, parent


def test_real_parent_prepare_train_and_save(produced):
    workspace, recipe, artifact, parent = produced
    before = {path: path.read_bytes() for path in parent.rglob("*") if path.is_file()}
    with open_prepared_field_candidate(workspace, recipe, artifact) as prepared:
        result = fit_field_candidate(prepared.parent, prepared.evidence, prepared.arrays,
                                    **prepared.budget, candidate_id="candidate")
        path = save_field_candidate_snapshot(workspace / "candidate.pt", result, prepared.parent, prepared.evidence,
            prepared.fit_report, prepared.arrays, node_id="surrogate", execution_fingerprint="a" * 64)
        assert path.is_file() and result.parent_identity == prepared.parent_identity
    assert before == {path: path.read_bytes() for path in parent.rglob("*") if path.is_file()}


def test_recipe_structure_changes_rejected(produced):
    workspace, recipe, artifact, _ = produced
    changed = copy.deepcopy(recipe)
    changed["nodes"][0]["parameters"]["hidden_dims"] = [8]
    with pytest.raises(ValueError, match="freeze complete"):
        with open_prepared_field_candidate(workspace, changed, artifact):
            pytest.fail("changed recipe admitted")


def test_worker_persists_epoch_and_retries_delivery_without_touching_parent(produced):
    from dsnnml.service.field_candidate_execution import execute_field_candidate

    workspace, recipe, artifact, parent = produced
    recipe = copy.deepcopy(recipe)
    recipe["nodes"][0]["parameters"]["incremental"]["assessment"] = {
        "retention_data": artifact, "adaptation_data": artifact}
    before = {path: path.read_bytes() for path in parent.rglob("*") if path.is_file()}
    first, second, third = (workspace.parent / name for name in ("attempt-one", "attempt-two", "attempt-three"))
    options = dict(candidate_id="stable-order", node_id="surrogate", execution_fingerprint="c" * 64)

    def stop(point):
        if point == "field_candidate_after_epoch_save":
            raise RuntimeError("durable epoch interruption")

    with pytest.raises(RuntimeError, match="durable epoch"):
        execute_field_candidate(first, recipe, artifact, **options, check=stop)
    result = execute_field_candidate(second, recipe, artifact, **options, resume_source_job_id=first.name)
    assert result["resumed_from_epoch"] == 1
    assert result["assessment"]["status"] == "review_required"
    assert not result["production_approved"]

    def no_training(point):
        assert point != "field_candidate_train_batch"

    again = execute_field_candidate(third, recipe, artifact, **options, resume_source_job_id=second.name, check=no_training)
    assert again["resumed_from_epoch"] == 2 and again["history"] == result["history"]
    assert Path(again["checkpoint"]).parent.parent == third
    assert before == {path: path.read_bytes() for path in parent.rglob("*") if path.is_file()}


@pytest.fixture(scope="module")
def inherited(produced):
    """Real internal worker; completion publication is an EXPLICIT test fixture.

    This does not exercise candidate API submission or real task-commit wiring.
    Ordinary parent creation above does use the existing production API.
    """
    from dsnnml.service.field_candidate_execution import execute_field_candidate

    workspace, recipe, artifact, ancestor = produced
    recipe = copy.deepcopy(recipe)
    recipe["nodes"][0]["parameters"]["incremental"]["assessment"] = {
        "retention_data": artifact, "adaptation_data": artifact}
    workspace = workspace.parent / "generation-one"
    order = json.loads((ancestor / "order.json").read_text(encoding="utf-8"))
    order.update(order_id="lineage-order-one", device="cpu", recipe_snapshot=copy.deepcopy(recipe),
                 data_bindings={"surrogate.training_data": artifact})
    _, fingerprint, candidate_id = field_order_identity(order)
    report = execute_field_candidate(workspace, recipe, artifact, candidate_id=candidate_id,
                                      node_id="surrogate", execution_fingerprint=fingerprint)
    (workspace / "order.json").write_text(json.dumps(order), encoding="utf-8")
    (workspace / "status.json").write_text(json.dumps({"job_id": workspace.name, "status": "succeeded"}), encoding="utf-8")
    records = {key: {"path": report[key], "size_bytes": Path(report[key]).stat().st_size,
                     "sha256": hashlib.sha256(Path(report[key]).read_bytes()).hexdigest()}
               for key in ("checkpoint", "onnx_step_model")}
    stage = workspace / "stages" / (hashlib.sha256(b"stage-1\0surrogate").hexdigest()[:20] + ".json")
    stage.parent.mkdir()
    stage.write_text(json.dumps({"schema_version": "1.3", "component": "FieldSurrogate", "stage_id": "stage-1",
        "node_id": "surrogate", "status": "succeeded", "execution_runtime": {"run_id": workspace.name},
        "execution_fingerprint": fingerprint, "artifacts": {key: report[key] for key in records},
        "artifact_integrity": records}), encoding="utf-8")
    next_recipe = copy.deepcopy(recipe)
    next_recipe["nodes"][0]["parameters"]["incremental"].update(parent_job_id=workspace.name,
        checkpoint_sha256=records["checkpoint"]["sha256"], model_sha256=records["onnx_step_model"]["sha256"])
    with np.load(artifact["uri"]) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["coarse_fields"][:28] += .1
    next_path = workspace.parent / "next-data.npz"
    np.savez(next_path, **arrays)
    next_artifact = copy.deepcopy(artifact)
    next_artifact.update(uri=str(next_path), checksum="sha256:" + hashlib.sha256(next_path.read_bytes()).hexdigest())
    next_artifact["metadata"]["dataset_version"] = "v3"
    return workspace, order, next_recipe, next_artifact, report, ancestor, artifact


def test_inherited_parent_preparation_and_worker_preserve_root(inherited):
    from dsnnml.service.field_candidate_execution import execute_field_candidate

    parent, order, recipe, artifact, first_report, _, _ = inherited
    before = {path: path.read_bytes() for path in parent.rglob("*") if path.is_file()}
    workspace = parent.parent / "generation-two"
    next_order = {**order, "order_id": "lineage-order-two", "recipe_snapshot": recipe,
                  "data_bindings": {"surrogate.training_data": artifact}}
    _, fingerprint, candidate_id = field_order_identity(next_order)
    result = execute_field_candidate(workspace, recipe, artifact, candidate_id=candidate_id,
        node_id="surrogate", execution_fingerprint=fingerprint)
    first = torch.load(first_report["checkpoint"], weights_only=True, map_location="cpu")
    second = torch.load(result["checkpoint"], weights_only=True, map_location="cpu")
    assert first["root_fit"] == second["root_fit"]
    assert first["frozen_identity"] == second["frozen_identity"]
    assert first["context"]["parent_identity"] != second["context"]["parent_identity"]
    assert first["context"]["dataset_fingerprint"] != second["context"]["dataset_fingerprint"]
    assert before == {path: path.read_bytes() for path in parent.rglob("*") if path.is_file()}


def test_inherited_preparation_uses_direct_parent_data_and_no_ancestor_reads(inherited, monkeypatch):
    from dsnnml.service import (
        candidate_parent,
        field_candidate_runtime,
        field_parent,
        field_snapshot_reader,
    )

    parent, _, recipe, artifact, report, ancestor, previous_artifact = inherited
    read_file = candidate_parent._read_file

    def only_direct(path, *args, **kwargs):
        assert ancestor not in Path(path).parents, "must not recursively load ancestor files"
        return read_file(path, *args, **kwargs)

    for module in (candidate_parent, field_candidate_runtime, field_parent, field_snapshot_reader):
        monkeypatch.setattr(module, "_read_file", only_direct)
    workspace = parent.parent / "next-preview"
    with open_prepared_field_candidate(workspace, recipe, artifact) as prepared:
        assert prepared.evidence["schema"] == "condition-field-inherited-v1"
        assert prepared.evidence["dataset_fingerprint"] == report["dataset_fingerprint"]
        assert prepared.root_fit["training_evidence"]["schema"] == "condition-field-training-v1"
    with pytest.raises(ValueError, match="new actual"):
        with open_prepared_field_candidate(workspace, recipe, previous_artifact):
            pytest.fail("immediate parent's training data is not new")


def test_inherited_order_identity_is_stable_for_retry_not_other_order(inherited):
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.model_graph import ExecutionPlanner

    _, order, _, _, _, _, _ = inherited
    graph, fingerprint, _ = field_order_identity(order)
    assert field_order_identity({**order, "run_id": "different-retry"})[1] == fingerprint
    assert field_order_identity({**order, "order_id": "different-order"})[1] != fingerprint
    changed = copy.deepcopy(order)
    changed["recipe_snapshot"]["nodes"][0]["parameters"]["incremental"]["reason"] = "changed reason"
    assert field_order_identity(changed)[1] != fingerprint
    changed = copy.deepcopy(order)
    changed["recipe_snapshot"]["nodes"][0]["parameters"]["incremental"]["assessment"]["retention_data"]["metadata"]["dataset_version"] = "changed"
    assert field_order_identity(changed)[1] != fingerprint
    assert GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph)).node_id("FieldSurrogate") == "surrogate"


@pytest.mark.parametrize("problem", ["ordinary_reader", "order", "budget", "structure", "missing_incremental"])
def test_inherited_reader_requires_explicit_producer_and_budget(inherited, problem):
    from dsnnml.service.field_snapshot_reader import read_field_snapshot_details

    _, order, _, _, report, _, _ = inherited
    parameters = copy.deepcopy(order["recipe_snapshot"]["nodes"][0]["parameters"])
    _, fingerprint, candidate_id = field_order_identity(order)
    if problem == "ordinary_reader":
        candidate_id = None
    elif problem == "order":
        candidate_id = "unrelated-order"
    elif problem == "budget":
        parameters["epochs"] += 1
    elif problem == "structure":
        parameters["hidden_dims"] = [8]
    else:
        parameters.pop("incremental")
    with pytest.raises(ValueError):
        read_field_snapshot_details(report["checkpoint"], sha256=hashlib.sha256(Path(report["checkpoint"]).read_bytes()).hexdigest(),
            node_id="surrogate", execution_fingerprint=fingerprint, expected_parameters=parameters, candidate_id=candidate_id)
