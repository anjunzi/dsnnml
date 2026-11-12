"""Public two-generation CPU acceptance; each fit <= 2 episodes x 4 steps."""

import json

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


@pytest.mark.parametrize("retry_second", [False, True])
@pytest.mark.parametrize("family", ["preset", "designed"])
def test_public_candidate_can_become_direct_parent(tmp_path, monkeypatch, retry_second, family):
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        artifact = environment(tmp_path / "root.npz").to_dict()
        semantics = declaration()
        semantics["state_variables"] = semantics["state_variables"][:1]
        artifact["metadata"]["control_semantics"] = semantics
        builder = preset if family == "preset" else custom_request
        body = builder(ArtifactRef.from_value(artifact))
        body["requested_delivery_format"] = "onnx"
        created = client.post("/production-orders", json=body)
        assert created.status_code == 202, created.text
        parent = created.json()["job_id"]
        assert wait(client, parent)["status"] == "succeeded"
        manager = app.state.manager
        with np.load(tmp_path / "root.npz", allow_pickle=False) as source:
            arrays = {key: source[key].copy() for key in source.files}
        for generation in (1, 2):
            for key in arrays:
                if key.endswith("initial_states"):
                    arrays[key] *= .7
            path = tmp_path / f"generation-{generation}.npz"
            np.savez(path, **arrays)
            dataset = ArtifactRef.from_local_file(f"generation-{generation}", path,
                kind="dataset", format="npz", metadata=artifact["metadata"]).to_dict()
            request = dict(schema_version="1.0", environment=dataset,
                parameters=dict(episodes=2, horizon=4, batch_size=2, lr=.0001, seed=19 + generation))
            preview = client.post(f"/jobs/{parent}/sac-candidates/validate", json=request)
            assert preview.status_code == 200 and preview.json()["submission_status"] == "conditional", preview.text
            if generation == 2 and retry_second:
                def fail(*args, **kwargs):
                    raise RuntimeError("injected second-generation finalization failure")
                monkeypatch.setattr("dsnnml.service.run_delivery.finalize_run_delivery", fail)
            body = {**request, "idempotency_key": f"generation-{generation}"}
            submitted = client.post(f"/jobs/{parent}/sac-candidates", json=body)
            assert submitted.status_code == 202, submitted.text
            child = submitted.json()["job_id"]
            done = wait(client, child)
            if generation == 2 and retry_second:
                assert done["status"] == "failed", done
                monkeypatch.undo()
                # Missing/corrupt direct progress must not silently retrain.
                progress = next((manager._job_dir(child) / "checkpoints/in_progress").glob("*-resume.json"))
                original = progress.read_bytes()
                try:
                    progress.write_bytes(b"{}")
                    count = len(manager._orders.list_runs())
                    with monkeypatch.context() as patch:
                        patch.setattr(manager._pool, "submit",
                                      lambda *a, **k: pytest.fail("bad retry must not queue"))
                        rejected = client.post(f"/jobs/{child}/retry", json={"idempotency_key": "bad-second"})
                        assert rejected.status_code == 409, rejected.text
                        assert len(manager._orders.list_runs()) == count
                finally:
                    progress.write_bytes(original)
                retry = client.post(f"/jobs/{child}/retry", json={"idempotency_key": "retry-second"})
                assert retry.status_code == 202, retry.text
                failed = child
                child = retry.json()["job_id"]
                done = wait(client, child)
                assert done["source_job_id"] == failed
                assert done["summary"]["resumed_from_episode"] == 2
            assert done["status"] == "succeeded", done
            summary = done["summary"]
            assert summary["updates"] == 7
            parent_order = manager.require_order_snapshot(parent)
            assert summary["candidate_initialization"]["parent_training_id"] == parent_order["order_id"]
            paired = summary["paired_assessment"]
            assert paired["parent_job_id"] == parent and not paired["production_approved"]
            assert set(paired["cohorts"]) == {"parent_test", "candidate_test"}
            order = manager.require_order_snapshot(child)
            spec = order["recipe_snapshot"]["nodes"][0]["parameters"]["incremental"]
            assert spec["parent_job_id"] == parent and spec["parent_order_id"] == parent_order["order_id"]
            assert "incremental" not in spec and order["order_id"] != parent_order["order_id"]
            card = json.loads((manager._job_dir(child) / "card.json").read_text(encoding="utf-8"))
            assert card["evaluation"]["paired_assessment"] == paired
            assert client.get(f"/jobs/{child}/model").status_code == 200
            if not (generation == 2 and retry_second):
                replay = client.post(f"/jobs/{parent}/sac-candidates", json=body)
                assert replay.status_code == 202 and replay.json()["idempotent_replay"], replay.text
                assert replay.json()["job_id"] == child
            parent = child
