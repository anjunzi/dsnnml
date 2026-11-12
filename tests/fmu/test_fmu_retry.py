"""Retry delivery isolation and verified FMU lineage reuse."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.fmu.packaging import available
from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from scripts.verify_installed_evolution import verify_fmu_recovery
from tests.service.test_cnn_api import _dataset, _request
from tests.service.test_joint_temporal import request as joint_request
from tests.service.test_sac_simulation import environment
from tests.service.test_sac_simulation import request as sac_request
from tests.service.test_temporal_field_api import wait
from tests.service.test_temporal_field_execution import source

pytestmark = pytest.mark.skipif(not available(), reason="optional real FMU build tools")


@pytest.mark.parametrize("component", ["cnn", "joint", "sac"])
@pytest.mark.parametrize("corrupt", [False, True])
def test_retry_reuses_only_verified_fmu_with_new_run_identity(tmp_path, monkeypatch, component, corrupt):
    if component == "cnn":
        _dataset(tmp_path / "data.npz")
        body = _request(tmp_path / "data.npz")
    elif component == "joint":
        body = joint_request(source(tmp_path))
    else:
        body = sac_request(environment(tmp_path / "data.npz"))
    body["requested_delivery_format"] = "fmu"
    real_upsert = ProductionOrderRepository.upsert_run
    failures = []

    def fail_commit(repository, info):
        if info["status"] == "succeeded" and not failures:
            failures.append(True)
            raise OSError("injected final Run commit failure")
        return real_upsert(repository, info)

    monkeypatch.setattr(ProductionOrderRepository, "upsert_run", fail_commit)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        first = response.json()["job_id"]
        status = wait(client, first)
        assert status["status"] == "failed", status
        assert client.get(f"/jobs/{first}/fmu").status_code == 409
        first_model = (tmp_path / "jobs" / first / "onnx/blackbox_step.onnx").read_bytes()
        first_fmu = (tmp_path / "jobs" / first / "fmu/model.fmu").read_bytes()
        if component == "sac":
            first_training = client.get(f"/jobs/{first}").json()["summary"]
        if corrupt:
            (tmp_path / "jobs" / first / "fmu/model.fmu").write_bytes(b"corrupt")
        response = client.post(f"/jobs/{first}/retry", json={"reason": "storage restored"})
        assert response.status_code == 202, response.text
        second = response.json()["job_id"]
        status = wait(client, second)
        assert status["status"] == "succeeded", status
        stages = client.get(f"/jobs/{second}/stages").json()
        if component == "sac":
            # Owned SAC must validate full episode state, never skip it via
            # generic completed-stage caching, even when the FMU is intact.
            assert stages[0]["cache_hit_count"] == 0, stages
            assert stages[0]["cache_reusable"] is False
            assert status["summary"]["resumed_from_episode"] == 3
            assert status["summary"]["history"] == first_training["history"]
            assert status["summary"]["updates"] == first_training["updates"]
            assert client.get(f"/jobs/{second}/model").content == first_model
            assert status["summary"]["fmu_package"]["native_load_and_steps"] == "passed"
        else:
            assert stages[0]["cache_hit_count"] == (0 if corrupt else 1), stages
        if not corrupt and component != "sac":
            assert stages[0]["cache_origin"]["source_job_id"] == first
            assert client.get(f"/jobs/{second}/model").content == first_model
            assert client.get(f"/jobs/{second}/fmu").content == first_fmu
        if not corrupt:
            mode = verify_fmu_recovery(
                component=body["recipe_snapshot"]["nodes"][0]["component"],
                source_job=first, stages=stages,
                source_summary=first_training if component == "sac" else {},
                summary=status["summary"], episodes=3 if component == "sac" else None,
                source_model=first_model, model=client.get(f"/jobs/{second}/model").content,
                source_fmu=first_fmu, fmu=client.get(f"/jobs/{second}/fmu").content)
            assert mode == ("episode_state" if component == "sac" else "stage_cache")
        card = client.get(f"/jobs/{second}/card").json()
        assert card["job_id"] == second != first
        assert second in card["artifacts"]["fmu"]
        assert first not in card["artifacts"]["fmu"]
        assert client.get(f"/jobs/{second}/fmu").status_code == 200
        for value in card["artifacts"].values():
            if isinstance(value, str) and str(tmp_path) in value:
                assert first not in value
                assert second in value
        if component == "cnn":
            assert Path(card["artifacts"]["checkpoint"]).is_file()
            assert Path(card["artifacts"]["report"]).is_file()
            if not corrupt:
                import numpy as np

                from dsnnml.domain.artifacts import ArtifactRef

                with np.load(tmp_path / "data.npz") as archive:
                    arrays = {key: archive[key] for key in archive.files}
                arrays["train_targets"] += .1
                candidate_data = tmp_path / "candidate.npz"
                np.savez(candidate_data, **arrays)
                artifact = ArtifactRef.from_local_file("new", candidate_data, kind="dataset", format="npz")
                response = client.post(f"/jobs/{second}/candidates", json={"artifact": artifact.to_dict(), "epochs": 1, "reason": "cached parent regression"})
                assert response.status_code == 202, response.text
                assert wait(client, response.json()["job_id"])["status"] == "succeeded"


def test_same_run_joint_node_reuses_verified_fmu(tmp_path):
    from dsnnml.service.node_runner import (
        NodeExecutionEnvelope,
        NodeExecutionRequest,
        NodeRuntimeResources,
    )
    from dsnnml.service.runner import build_production_node_runner_registry
    from dsnnml.service.stage_manifest import StageManifestStore
    from tests.service.test_joint_temporal import parameters

    artifact = source(tmp_path)
    request = NodeExecutionRequest(request_id="fmu-cache", envelope=NodeExecutionEnvelope(
        graph_id="joint", node_id="joint", stage_id="joint", component="JointTemporalField",
        input_ports=("training_data",), output_ports=("predictions",), inputs={"training_data": artifact},
        parameters=parameters(), execution_fingerprint="a" * 64),
        runtime=NodeRuntimeResources.from_local_workspace("cache-run", tmp_path,
            metadata={"requested_delivery_format": "fmu", "execution_shape": "joint_temporal_v1"}))
    registry = build_production_node_runner_registry("JointTemporalField")
    observer = StageManifestStore(tmp_path / "stages")
    first = registry.execute_request(request, observer=observer)
    repeated = registry.execute_request(request, observer=observer)
    assert first.cache_hit is False and repeated.cache_hit is True
    assert repeated.artifacts["fmu"] == first.artifacts["fmu"]
    assert repeated.outputs["summary"]["fmu_package"]["native_load_and_steps"] == "passed"
