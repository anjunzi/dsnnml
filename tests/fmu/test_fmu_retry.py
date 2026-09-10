"""Retry delivery isolation and same-Run verified FMU node caching."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.fmu.packaging import available
from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service.test_cnn_api import _dataset, _request
from tests.service.test_joint_temporal import request as joint_request
from tests.service.test_sac_simulation import environment
from tests.service.test_sac_simulation import request as sac_request
from tests.service.test_temporal_field_api import wait
from tests.service.test_temporal_field_execution import source

pytestmark = pytest.mark.skipif(not available(), reason="optional real FMU build tools")


@pytest.mark.parametrize("component", ["cnn", "joint", "sac"])
def test_retry_regenerates_verified_fmu_with_new_run_identity(tmp_path, monkeypatch, component):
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
        response = client.post(f"/jobs/{first}/retry", json={"reason": "storage restored"})
        assert response.status_code == 202, response.text
        second = response.json()["job_id"]
        status = wait(client, second)
        assert status["status"] == "succeeded", status
        stages = client.get(f"/jobs/{second}/stages").json()
        # Cross-Run completed-stage import is not enabled for these components.
        assert stages[0]["cache_hit_count"] == 0, stages
        card = client.get(f"/jobs/{second}/card").json()
        assert card["job_id"] == second != first
        assert second in card["artifacts"]["fmu"]
        assert first not in card["artifacts"]["fmu"]
        assert client.get(f"/jobs/{second}/fmu").status_code == 200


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
