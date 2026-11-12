"""Real owner queue/spawn/delivery tests, each fit at most two four-step episodes."""

import json
from concurrent.futures import Future

import numpy as np
import onnx  # noqa: F401 -- Windows native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.domain.test_sac_semantics import declaration
from tests.service.test_sac_designed_training import custom_request
from tests.service.test_sac_preset_retraining import preset
from tests.service.test_sac_simulation import environment, wait


@pytest.mark.parametrize("fail_finalization", [False, True, "cancel"])
@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("parent_batch", [2, 6])
def test_real_candidate_owner_lifecycle(tmp_path, monkeypatch, fail_finalization, family, parent_batch):
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        artifact = environment(tmp_path / "parent.npz").to_dict()
        semantics = declaration()
        semantics["state_variables"] = semantics["state_variables"][:1]
        artifact["metadata"]["control_semantics"] = semantics
        builder = preset if family == "preset" else custom_request
        body = builder(ArtifactRef.from_value(artifact))
        body["requested_delivery_format"] = "onnx"
        body["recipe_snapshot"]["nodes"][0]["parameters"]["batch_size"] = parent_batch
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        parent_id = response.json()["job_id"]
        parent_done = wait(client, parent_id)
        assert parent_done["status"] == "succeeded"
        if parent_batch == 6:
            assert [row["episode"] for row in parent_done["summary"]["history"]] == [2]
            assert parent_done["summary"]["best_episode"] == 2
        with np.load(tmp_path / "parent.npz", allow_pickle=False) as source:
            arrays = {key: source[key].copy() for key in source.files}
        for key in arrays:
            if key.endswith("initial_states"):
                arrays[key] *= .7
        np.savez(tmp_path / "candidate.npz", **arrays)
        candidate = ArtifactRef.from_local_file("new", tmp_path / "candidate.npz", kind="dataset", format="npz",
            metadata=artifact["metadata"]).to_dict()
        request = dict(schema_version="1.0", environment=candidate,
                       parameters=dict(episodes=2, horizon=4, batch_size=2, lr=.0001, seed=19))
        manager = app.state.manager
        if fail_finalization:
            def fail(*args, **kwargs):
                if fail_finalization == "cancel":
                    manager.cancel(args[0].job_id, reason="withdraw candidate")
                    args[0].cancellation_token.raise_if_requested("test_after_delivery")
                raise RuntimeError("injected after candidate node delivery")
            monkeypatch.setattr("dsnnml.service.run_delivery.finalize_run_delivery", fail)
        preview = client.post(f"/jobs/{parent_id}/sac-candidates/validate", json=request)
        assert preview.status_code == 200 and preview.json()["submission_status"] == "conditional", preview.text
        assert len(manager._orders.list_runs()) == 1
        response = client.post(f"/jobs/{parent_id}/sac-candidates", json={**request, "idempotency_key": "candidate-key"})
        assert response.status_code == 202, response.text
        info = response.json()
        order_id, replayed = info["order_id"], info["idempotent_replay"]
        assert info["delivery_capability"]["downloadable_formats"] == ["onnx"]
        assert not replayed and order_id != manager.require_order_snapshot(parent_id)["order_id"]
        done = wait(client, info["job_id"])
        expected_status = "canceled" if fail_finalization == "cancel" else "failed" if fail_finalization else "succeeded"
        assert done["status"] == expected_status, done
        root = manager._job_dir(info["job_id"])
        if fail_finalization:
            assert not (root / "onnx/blackbox_step.onnx").exists()
            assert not (root / "sac").exists()
            assert (root / "_incomplete/final-artifacts/onnx/blackbox_step.onnx").is_file()
            assert (root / "_incomplete/final-artifacts/sac/selected_weights.pt").is_file()
            assert list((root / "checkpoints/in_progress").glob("*-resume.json"))
            assert done["artifact_quarantine"]
            if fail_finalization == "cancel":
                rejected = client.post(f"/jobs/{info['job_id']}/retry", json={"idempotency_key": "cancel-retry"})
                assert rejected.status_code == 409 and "SAC" in rejected.json()["error"]["code"]
                with pytest.raises(ValueError, match="directly failed"):
                    manager._retry_sac_candidate(info["job_id"], idempotency_key="not-retryable")
                assert len(client.get("/jobs").json()["jobs"]) == 2
                return
            before = {p.name: p.read_bytes() for p in (root / "checkpoints/in_progress").iterdir()}
            monkeypatch.undo()
            with monkeypatch.context() as patch:
                patch.setattr("dsnnml.service.checkpoint_integrity.inspect_checkpoint", lambda *a, **k: (None, {}, "missing"))
                with pytest.raises(ValueError, match="direct complete episode"):
                    manager._retry_sac_candidate(info["job_id"], idempotency_key="missing-checkpoint")
                rejected = client.post(f"/jobs/{info['job_id']}/retry", json={"idempotency_key": "missing-checkpoint"})
                assert rejected.status_code == 409 and str(tmp_path) not in rejected.text
                assert len(manager._orders.list_runs()) == 2
            retry_body = dict(idempotency_key="retry-key", reason="test recovery")
            preview = client.post(f"/jobs/{info['job_id']}/retry/validate", json=retry_body)
            assert preview.status_code == 200 and preview.json()["eligible"], preview.text
            assert preview.json()["checkpoint_eligibility"] == "not_fully_evaluated"
            assert len(manager._orders.list_runs()) == 2
            response = client.post(f"/jobs/{info['job_id']}/retry", json=retry_body)
            assert response.status_code == 202, response.text
            retry, replayed = response.json(), response.json()["idempotent_replay"]
            assert not replayed
            recovered = wait(client, retry["job_id"])
            assert recovered["status"] == "succeeded", recovered
            assert recovered["summary"]["resumed_from_episode"] == 2 and recovered["summary"]["updates"] == 7
            assert recovered["summary"]["paired_assessment"]["contract"] == "sac-fixed-test-pair-v1"
            assert recovered["source_job_id"] == info["job_id"] and recovered["order_id"] == order_id
            assert before == {p.name: p.read_bytes() for p in (root / "checkpoints/in_progress").iterdir()}
            again, replayed = manager._retry_sac_candidate(info["job_id"], idempotency_key="retry-key", reason="test recovery")
            assert replayed and again["job_id"] == retry["job_id"]
            from dsnnml.service.order_repository import OrderConflictError
            with pytest.raises(OrderConflictError):
                manager._retry_sac_candidate(info["job_id"], idempotency_key="retry-key", reason="changed reason")
            assert len(manager._orders.list_runs()) == 3
        else:
            assert done["summary"]["updates"] == 7
            assert done["summary"]["candidate_initialization"]["parent_training_id"] == manager.require_order_snapshot(parent_id)["order_id"]
            assert client.get(f"/jobs/{info['job_id']}/model").status_code == 200
            card = json.loads((root / "card.json").read_text(encoding="utf-8"))
            assert "incremental" in card["model_contract"]["model_graph"]["nodes"][0]["parameters"]
            paired = card["evaluation"]["paired_assessment"]
            assert paired == done["summary"]["paired_assessment"]
            assert paired["parent_job_id"] == parent_id and paired["horizon"] == 4
            assert set(paired["cohorts"]) == {"parent_test", "candidate_test"}
            assert not paired["test_used_for_selection"] and not paired["production_approved"]
            assert not list((root / "checkpoints/in_progress").glob("*-resume.json"))
            again, same_order, replayed = manager._submit_sac_candidate(parent_id, request, idempotency_key="candidate-key")
            assert replayed and same_order == order_id and again["job_id"] == info["job_id"]
            dispatched = []
            def queued(*args, **kwargs):
                dispatched.append(args)
                return Future()
            monkeypatch.setattr(manager._pool, "submit", queued)
            queued_run, _, replayed = manager._submit_sac_candidate(parent_id, request, idempotency_key="queued-key")
            assert not replayed and len(dispatched) == 1
            assert manager.cancel(queued_run["job_id"], reason="withdraw queued")["status"] == "canceled"
            again, _, replayed = manager._submit_sac_candidate(parent_id, request, idempotency_key="queued-key")
            assert replayed and again["status"] == "canceled" and len(dispatched) == 1
        assert len(client.get("/jobs").json()["jobs"]) == 3
