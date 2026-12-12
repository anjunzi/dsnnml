"""Native snapshots are produced by the real fixed field graph, not an API claim."""

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.models.gnn_topology import GNNTopologyConfig, GNNTopologyModel
from dsnnml.models.reduction import PODReducer, PODReducerConfig
from dsnnml.service.app import create_app
from dsnnml.service.gnn_snapshot import gnn_dataset_fingerprint, validate_gnn_snapshot
from dsnnml.service.node_runner import NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner
from tests.service.test_gnn_snapshot import arrays
from tests.service.test_service_e2e import _wait_terminal

ROOT = Path(__file__).resolve().parents[2]


def inline_runner():
    registry = NodeRunnerRegistry()
    for component in ("PODReducer", "GNNTopologyModel", "PODDecoder"):
        registry.register(build_production_node_runner(component))
    return DefaultJobRunner(node_runners=registry)


def request(root, *, pinn=False, aggregator="sage", device="cpu"):
    path = root / "field.npz"
    conditions, fields, *_ = arrays()
    np.savez_compressed(path, conditions=conditions, fields=fields)
    body = json.loads((ROOT / "sample_data/minimal_field_chain/production_order.local.json").read_text(encoding="utf-8"))
    recipe = body["recipe_snapshot"]
    if not pinn:
        recipe["nodes"] = [node for node in recipe["nodes"] if node["component"] != "PINNConstraint"]
    network = next(node for node in recipe["nodes"] if node["component"] == "GNNTopologyModel")
    network["parameters"].update(condition_variables=["position", "angle"], field_variables=["pressure"],
                                  n_rings=3, n_sectors=4, n_vars=1, hidden_dim=8, n_layers=1, dropout=0.,
                                  epochs=2, aggregator=aggregator, train_ratio=.5, val_ratio=.25, test_ratio=.25, split_seed=42)
    next(node for node in recipe["nodes"] if node["component"] == "PODReducer")["parameters"]["n_modes"] = 3
    artifact = ArtifactRef.from_local_file("graph-field", path, kind="dataset", format="npz").to_dict()
    body["data_bindings"] = {"pod.snapshots": artifact, "network.conditions": artifact}
    body["device"] = device
    body["acceptance_criteria"] = []
    body["delivery_options"] = {"onnx_simplify": False, "fmu_readiness_check": False}
    body.pop("idempotency_key", None)
    return body


@pytest.mark.parametrize("device,aggregator,pinn", [("cpu", "sage", False), ("cpu", "gat", True),
                                                    ("cuda:0", "sage", True), ("cuda:0", "gat", False)])
def test_real_graph_exports_portable_snapshot_without_opening_candidates(tmp_path, device, aggregator, pinn):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    body = request(tmp_path, pinn=pinn, aggregator=aggregator, device=device)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        result = _wait_terminal(client, job)
        assert result["status"] == "succeeded", result.get("error")
        stage = next(item for item in client.get(f"/jobs/{job}/stages").json() if item["component"] == "GNNTopologyModel")
        path = Path(stage["artifacts"]["native_snapshot"])
        assert path == jobs / job / "gnn/gnn_field.pt"
        assert stage["artifact_integrity"]["native_snapshot"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        payload = torch.load(path, map_location="cpu", weights_only=True)
        physics = payload["physics"]
        assert physics["enabled"] == pinn
        assert ("physics_contract" in payload) is pinn
        with torch.device("meta"):
            expected = GNNTopologyModel(GNNTopologyConfig(**payload["config"]))
        validate_gnn_snapshot(payload, vars(expected.config), expected.state_dict(), physics, require_physics_contract=pinn)
        if pinn:
            assert result["summary"]["physics_contract"] == payload["physics_contract"]
            assert client.get(f"/jobs/{job}/card").json()["physics"]["physics_contract"] == payload["physics_contract"]
        conditions, fields, *_ = arrays()
        order = torch.randperm(12, generator=torch.Generator().manual_seed(42)).numpy()
        identity = gnn_dataset_fingerprint(conditions, fields, order[:6], order[6:9], order[9:])
        assert payload["dataset_fingerprint"] == identity
        assert stage["outputs"]["stage_state"]["dataset_fingerprint"] == identity
        assert result["summary"]["dataset_fingerprint"] == identity
        assert client.get(f"/jobs/{job}/card").json()["extra"]["dataset_fingerprint"] == identity
        reducer = PODReducer(PODReducerConfig(**payload["pod"]["config"]))
        reducer.load_state_dict(payload["pod"]["state_dict"])
        model = GNNTopologyModel(GNNTopologyConfig(**payload["config"])).attach_pod(reducer).eval()
        model.load_state_dict(payload["state_dict"])
        response = client.get(f"/jobs/{job}/model")
        response.raise_for_status()
        from dsnnml.service.parent_snapshot import read_pinned_snapshot

        pinned = read_pinned_snapshot(jobs / job, {
            "parent_job_id": job, "reason": "internal snapshot read regression",
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "model_sha256": hashlib.sha256(response.content).hexdigest(),
        }, "GNNTopologyModel")
        assert pinned["dataset_fingerprint"] == identity
        session = ort.InferenceSession(response.content, providers=["CPUExecutionProvider"])
        with torch.no_grad():
            reference = model.reconstruct(torch.from_numpy(conditions)).numpy()
        actual = session.run(None, {session.get_inputs()[0].name: conditions})[0]
        np.testing.assert_allclose(actual, reference, rtol=1e-4, atol=1e-5)
        from dsnnml.service.gnn_candidate_assessment import compare_gnn_models

        parameters = next(node["parameters"] for node in body["recipe_snapshot"]["nodes"] if node["component"] == "GNNTopologyModel")
        assessment_ref = copy.deepcopy(body["data_bindings"]["network.conditions"])
        assessment_ref["metadata"] = {"contract_id": "annulus-field-pairs-v1", "dataset_version": "synthetic-test-v1",
                                      "condition_variables": parameters["condition_variables"], "field_variables": parameters["field_variables"],
                                      "topology": {key: parameters[key] for key in ("n_rings", "n_sectors", "n_vars")}}
        assessment = compare_gnn_models(response.content, response.content, {
            "retention_data": assessment_ref, "adaptation_data": assessment_ref,
        }, parameters, parent_pod=payload["pod"])
        holdout = order[9:]
        independent_rmse = np.sqrt(np.mean((actual[holdout].astype(np.float64) - fields[holdout]) ** 2))
        for comparison in assessment["datasets"].values():
            assert comparison["parent_metrics"]["pressure"]["rmse"] == pytest.approx(independent_rmse, rel=1e-5)
            assert comparison["comparison"]["pressure"]["rmse_increase"] == 0
            assert comparison["sample_count"] == 3 and comparison["metric_row_count"] == 36
        prerequisite = client.get(f"/jobs/{job}/candidate-parent-validation").json()
        assert prerequisite["eligible"] is True


@pytest.mark.parametrize("pinn,fingerprint_change", [(False, None), (False, "sha256"), (False, "training_sha256"),
                                                    (False, "split_sha256"), (True, None), (True, "missing_physics"),
                                                    (True, "changed_physics")])
def test_native_save_failure_preserves_final_epoch_for_retry(tmp_path, monkeypatch, pinn, fingerprint_change):
    from dsnnml.service import gnn_snapshot
    from dsnnml.training.resume_checkpoint import RunCheckpointStore

    body = request(tmp_path, pinn=pinn)
    jobs = tmp_path / "jobs"
    save = gnn_snapshot.save_gnn_snapshot
    triggered = []
    def fail(*args, **kwargs):
        if not triggered:
            triggered.append(True)
            raise OSError("injected native save failure")
        return save(*args, **kwargs)
    monkeypatch.setattr(gnn_snapshot, "save_gnn_snapshot", fail)
    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        failed = _wait_terminal(client, source)
        assert failed["status"] == "failed" and "native save failure" in failed["error"]
        manifests = list((jobs / source / "checkpoints/in_progress").glob("*-resume.json"))
        assert len(manifests) == 1
        assert json.loads(manifests[0].read_text(encoding="utf-8"))["completed_epoch"] == 2
        before = manifests[0].read_bytes()
        restore = RunCheckpointStore.restore
        def changed_identity(store, *args, **kwargs):
            result = restore(store, *args, **kwargs)
            if fingerprint_change is not None and store.component == "GNNTopologyModel" and result.payload is not None:
                payload = copy.deepcopy(result.payload)
                contract = payload["ordinary_state"]["contract"]
                if fingerprint_change == "missing_physics":
                    contract.pop("physics_contract")
                elif fingerprint_change == "changed_physics":
                    contract["physics_contract"]["operators"]["area_weights_sha256"] = "0" * 64
                else:
                    contract["dataset_fingerprint"][fingerprint_change] = "0" * 64
                return replace(result, payload=payload)
            return result
        monkeypatch.setattr(RunCheckpointStore, "restore", changed_identity)
        response = client.post(f"/jobs/{source}/retry", json={})
        assert response.status_code == 202, response.text
        retry = response.json()["job_id"]
        result = _wait_terminal(client, retry)
        if fingerprint_change is not None:
            assert result["status"] == "failed", result
            assert "epoch contract mismatch" in result["error"]
            assert not [event for event in client.get(f"/jobs/{retry}/events").json() if event["event"] == "epoch"]
            assert client.get(f"/jobs/{retry}/model").status_code == 409
            assert manifests[0].read_bytes() == before
            return
        assert result["status"] == "succeeded", result.get("error")
        assert result["summary"]["resumed_from_epoch"] == 2
        events = [event for event in client.get(f"/jobs/{retry}/events").json() if event["event"] == "epoch"]
        assert len(events) == 0
        assert (jobs / retry / "gnn/gnn_field.pt").exists()
        assert manifests[0].read_bytes() == before


def test_pre_snapshot_completed_contract_is_not_reused(tmp_path, monkeypatch):
    from dsnnml.service import runner as runner_module
    from dsnnml.service.node_runner import NodeExecutionError
    from tests.service.test_anomaly_cache_version import _job_context

    body = request(tmp_path)
    # This direct runner fixture bypasses HTTP order creation, but its real
    # decoder still requires the original synthetic order identity.
    body["order_id"] = "synthetic-old-graph-contract"
    runner = inline_runner()
    workspace = tmp_path / "run"
    first = _job_context(workspace, body)
    first.delivery_options = body["delivery_options"]
    fingerprint = runner_module.stage_fingerprint
    def old_contract(*args, **kwargs):
        parameters = dict(kwargs.get("execution_parameters") or {})
        if "__graph_artifact_contract__" in parameters:
            parameters["__graph_artifact_contract__"] = "4.0"
        return fingerprint(*args, **{**kwargs, "execution_parameters": parameters})
    with monkeypatch.context() as patch:
        patch.setattr(runner_module, "stage_fingerprint", old_contract)
        runner(first)
    second = _job_context(workspace, body)
    second.delivery_options = body["delivery_options"]
    checkpoint_root = workspace / "checkpoints/in_progress"
    checkpoints = {path: path.read_bytes() for path in checkpoint_root.rglob("*") if path.is_file()}
    assert checkpoints
    snapshot = workspace / "gnn/gnn_field.pt"
    original_snapshot = snapshot.read_bytes()
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("stale checkpoint must not retrain"))
    # Exact CPU recovery rejects an incompatible checkpoint instead of silently
    # starting fresh. The old stage may neither bypass this gate nor retrain.
    with pytest.raises(NodeExecutionError, match="required resume rejected: execution_fingerprint_mismatch"):
        runner(second)
    assert {path: path.read_bytes() for path in checkpoint_root.rglob("*") if path.is_file()} == checkpoints
    assert snapshot.read_bytes() == original_snapshot
