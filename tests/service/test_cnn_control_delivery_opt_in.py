"""Explicit opt-in: one 3-epoch CPU fit per Runner/Manager/HTTP entry.

DSNNML_ALLOW_CONTROLLED_CNN_DELIVERY=1 requires user authorization (standing
minimal local CPU authorization is sufficient).
Two synthetic samples per split, one training batch per epoch. No GPU,
stress, production state, dependency install or publication outside tmp_path.
"""

import json
import os
import time

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.cnn_control_budget import FIELD, settle_control_budget
from dsnnml.service.cnn_control_config import CNNControlServiceConfig
from dsnnml.service.cnn_control_plan import read_control_plan
from dsnnml.service.cnn_control_registry import CNNControlRegistry
from dsnnml.service.job_manager import JobManager
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.runner import DefaultJobRunner, JobContext
from tests.service.test_cnn_control_authority import prepared
from tests.service.test_cnn_control_preview import source
from tests.service.test_cnn_control_qualification import manifest


@pytest.mark.skipif(os.environ.get("DSNNML_ALLOW_CONTROLLED_CNN_DELIVERY") != "1",
    reason="requires explicit minimal controlled CNN real-delivery CPU authorization")
@pytest.mark.skipif(os.name != "nt", reason="Controlled delivery requires Windows owned policy preflight")
@pytest.mark.parametrize("entry", ["runner", "manager", "http"])
def test_real_controlled_runner_trains_exports_and_settles(tmp_path, entry):
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    _, record, plan, save = prepared(jobs)
    root = jobs / "root"
    data_path = tmp_path / "tiny-grids.npz"
    arrays = {}
    for index, split in enumerate(("train", "validation", "test")):
        grids = (np.arange(24, dtype=np.float32).reshape(2, 1, 3, 4) + index) / 24
        arrays[split + "_grids"] = grids
        arrays[split + "_targets"] = grids.mean(axis=(2, 3))
    np.savez_compressed(data_path, **arrays)
    record["order"]["data_bindings"] = {"cnn.training_data": ArtifactRef.from_local_file(
        "tiny-grid", data_path, kind="dataset", format="npz").to_dict()}
    value = read_control_plan(plan)
    record["order"]["training_control"] = {"node_id": "cnn", "budget_seconds": 60,
        "control": {key: value["initial"][key] for key in ("warmup", "interval", "minimum", "maximum", "fallback")},
        "policy_reference": value["policy_reference"]}
    save()
    repository = ProductionOrderRepository(jobs)
    repository.reserve(order=record["order"], job_id="root", request_fingerprint="opt-in",
        idempotency_key=None)
    repository.upsert_run(record["run"])
    raw, _ = source()
    registry = CNNControlRegistry(tmp_path / "registry")
    registry.register(raw, plan)  # actual isolated policy preflight, not a mock
    qualifications = tmp_path / "test-qualifications.json"
    qualifications.write_text(json.dumps(manifest(plan)), encoding="utf-8")
    config = CNNControlServiceConfig(registry.root, qualifications)
    if entry != "runner":
        record["order"]["name"] = "minimal controlled CPU"
        client = None
        if entry == "http":
            app = create_app(jobs_dir=tmp_path / "managed-jobs", cnn_control_config=config)
            client = TestClient(app)
            manager = app.state.manager
        else:
            manager = JobManager(tmp_path / "managed-jobs", cnn_control_config=config)
        try:
            if client is None:
                info, _, _ = manager.submit_production_order(order=record["order"], idempotency_key="controlled-root")
            else:
                assert client.get("/capabilities/cnn-training-control").json()["submission_supported"] is True
                response = client.post("/production-orders", json={**record["order"], "idempotency_key": "controlled-root"})
                assert response.status_code == 202, response.text
                info = response.json()
            run_id = info["job_id"]
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                info = manager.get(run_id) if client is None else client.get(f"/jobs/{run_id}").json()
                if info["status"] not in ("pending", "running", "canceling"):
                    break
                time.sleep(.05)
            assert info["status"] == "succeeded", info
            persisted = manager._orders.get_run(run_id)
            assert persisted["status"] == "succeeded"
            assert persisted[FIELD]["active"] is None
            assert persisted[FIELD]["operations"]["cnn-control-root"]["state"] == "settled"
            onnx.checker.check_model(onnx.load(str(manager.model_path(run_id))))
            before = persisted[FIELD]
            if client is None:
                replay, _, replayed = manager.submit_production_order(order=record["order"], idempotency_key="controlled-root")
            else:
                response = client.post("/production-orders", json={**record["order"], "idempotency_key": "controlled-root"})
                assert response.status_code == 202, response.text
                replay = response.json()
                replayed = replay["idempotent_replay"]
                response = client.post(f"/jobs/{run_id}/retrain", json={"idempotency_key": "controlled-fresh"})
                assert response.status_code == 202, response.text
                fresh_id = response.json()["job_id"]
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline:
                    fresh = client.get(f"/jobs/{fresh_id}").json()
                    if fresh["status"] not in ("pending", "running", "canceling"):
                        break
                    time.sleep(.05)
                assert fresh["status"] == "succeeded", fresh
                fresh_order = manager.require_order_snapshot(fresh_id)
                assert fresh_order["order_id"] != record["order"]["order_id"]
                assert fresh_order["training_control"] == record["order"]["training_control"]
                assert fresh_order["initialization_policy"] == "fresh"
                assert fresh["root_job_id"] == fresh_id and not fresh["source_job_id"]
                fresh_ledger = manager._orders.get_run(fresh_id)[FIELD]
                assert fresh_ledger["binding"]["budget_id"] != before["binding"]["budget_id"]
                assert fresh_ledger["active"] is None
                fresh_card = json.loads(manager.card_path(fresh_id).read_text(encoding="utf-8"))
                assert len(fresh_card["training"]["history"]) == 3
                assert fresh_card["training"]["history"][0]["control_outcome"] == "not_due"
                onnx.checker.check_model(onnx.load(str(manager.model_path(fresh_id))))
                qualifications.write_text(json.dumps(manifest(plan, "revoked")), encoding="utf-8")
                count = len(manager.list_orders())
                denied = client.post(f"/jobs/{run_id}/retrain", json={})
                assert denied.status_code == 422, denied.text
                assert len(manager.list_orders()) == count
            assert replayed and replay["job_id"] == run_id
            assert manager._orders.get_run(run_id)[FIELD] == before
        finally:
            if client is not None:
                client.close()
            manager.shutdown(wait=True)
        return
    ctx = JobContext("root", "cpu", root, root / "events.jsonl", root / "card.json",
        model_path=root / "onnx/blackbox_step.onnx", extra={"production_order": record["order"],
            "model_graph": record["order"]["recipe_snapshot"], "order_repository": repository})
    summary = DefaultJobRunner(cnn_control_config=config)(ctx)
    assert summary["delivery_capability"]["primary_artifact_ready"] is True
    assert summary["delivery_capability"]["available_formats"] == ["onnx"]
    onnx.checker.check_model(onnx.load(str(ctx.model_path)))
    card = json.loads(ctx.card_path.read_text(encoding="utf-8"))
    history = card["training"]["history"]
    assert len(history) == 3
    assert [row["control_outcome"] for row in history] == ["not_due", "accepted", "not_due"]
    assert history[1]["lr_next"] == pytest.approx(.02)
    assert history[2]["lr"] == history[1]["lr_next"]
    stages = ctx.extra["stage_manifests"].list()
    assert len(stages) == 1 and stages[0]["status"] == "succeeded"
    ledger = repository.get_run("root")[FIELD]
    assert ledger["active"] is None and ledger["charged_ms"] > 0
    assert ledger["operations"]["cnn-control-root"]["state"] == "settled"
    assert settle_control_budget(repository, "root", "cnn-control-root")["replayed"] is True
    # This test invokes the real Runner, not JobManager terminal-state handling.
    assert repository.get_run("root")["status"] == "running"


@pytest.mark.skipif(os.name == "nt", reason="Actual non-Windows policy registration refusal")
def test_nonwindows_control_registration_refuses_without_artifacts(tmp_path, monkeypatch):
    from dsnnml.service import cnn_control_preview as preview

    raw, plan = source()
    registry = CNNControlRegistry(tmp_path / "registry")

    def forbidden(*args, **kwargs):
        pytest.fail("unsupported policy preflight started a process")

    monkeypatch.setattr(preview, "run_owned_preview", forbidden)
    monkeypatch.setattr(preview, "run_persistent_control_preview", forbidden)
    with pytest.raises(preview.ControlPreviewError, match="preview_platform_unsupported"):
        registry.register(raw, plan)
    assert registry.root.is_dir()
    assert list(registry.root.iterdir()) == []
