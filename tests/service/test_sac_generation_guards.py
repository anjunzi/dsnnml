"""Second-generation HTTP rejection; two bounded fits build a shared parent."""

from copy import deepcopy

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


@pytest.fixture(scope="module", params=["preset", "designed"])
def successful_candidate(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("sac-generation-guards")
    app = create_app(jobs_dir=root / "jobs")
    with TestClient(app) as client:
        ref = environment(root / "root.npz").to_dict()
        semantics = declaration()
        semantics["state_variables"] = semantics["state_variables"][:1]
        ref["metadata"]["control_semantics"] = semantics
        builder = preset if request.param == "preset" else custom_request
        body = builder(ArtifactRef.from_value(ref))
        body["requested_delivery_format"] = "onnx"
        submitted = client.post("/production-orders", json=body)
        assert submitted.status_code == 202, submitted.text
        parent = submitted.json()["job_id"]
        assert wait(client, parent)["status"] == "succeeded"
        with np.load(root / "root.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        requests = []
        for generation in (1, 2):
            for name in arrays:
                if name.endswith("initial_states"):
                    arrays[name] *= .7
            path = root / f"generation-{generation}.npz"
            np.savez(path, **arrays)
            dataset = ArtifactRef.from_local_file(f"generation-{generation}", path, kind="dataset", format="npz",
                metadata=ref["metadata"]).to_dict()
            requests.append(dict(schema_version="1.0", environment=dataset,
                parameters=dict(episodes=2, horizon=4, batch_size=2, lr=.0001, seed=19)))
        first = client.post(f"/jobs/{parent}/sac-candidates", json={**requests[0], "idempotency_key": "first"})
        assert first.status_code == 202, first.text
        child = first.json()["job_id"]
        assert wait(client, child)["status"] == "succeeded"
        yield client, app.state.manager, child, requests, root


@pytest.mark.parametrize("fault", ["overlap", "dynamics", "semantics", "weights", "stage", "order"])
def test_second_generation_invalid_parent_or_data_never_queues(successful_candidate, monkeypatch, fault):
    client, manager, parent, requests, root = successful_candidate
    request = deepcopy(requests[1])
    before = len(manager._orders.list_runs())
    monkeypatch.setattr(manager._pool, "submit", lambda *a, **k: pytest.fail("invalid candidate must not queue"))
    restore = None
    if fault == "overlap":
        request["environment"] = deepcopy(requests[0]["environment"])
    elif fault in ("dynamics", "semantics"):
        with np.load(root / "generation-2.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        metadata = deepcopy(request["environment"]["metadata"])
        if fault == "dynamics":
            arrays["A"] *= .5
        else:
            metadata["control_semantics"]["time_step_seconds"] = 2.
        path = root / f"changed-{fault}.npz"
        np.savez(path, **arrays)
        request["environment"] = ArtifactRef.from_local_file("changed", path, kind="dataset", format="npz",
            metadata=metadata).to_dict()
    else:
        directory = manager._job_dir(parent)
        path = (directory / "sac/selected_weights.pt" if fault == "weights" else
                directory / "order.json" if fault == "order" else next((directory / "stages").glob("*.json")))
        restore = (path, path.read_bytes())
        path.write_bytes(b"{}")
    try:
        preview = client.post(f"/jobs/{parent}/sac-candidates/validate", json=request)
        assert preview.status_code == 200, preview.text
        assert not preview.json()["eligible"] and preview.json()["submission_status"] == "not_available"
        submitted = client.post(f"/jobs/{parent}/sac-candidates", json={**request, "idempotency_key": fault})
        assert submitted.status_code == 409, submitted.text
        assert str(root) not in submitted.text
        assert len(manager._orders.list_runs()) == before
    finally:
        if restore:
            restore[0].write_bytes(restore[1])


def test_candidate_parent_cannot_be_used_as_retry_source(successful_candidate, monkeypatch):
    client, manager, parent, requests, _ = successful_candidate
    before = len(manager._orders.list_runs())
    monkeypatch.setattr(manager._pool, "submit", lambda *a, **k: pytest.fail("wrong retry source must not queue"))
    retry = client.post(f"/jobs/{parent}/retry", json={"idempotency_key": "parent-not-failed"})
    assert retry.status_code == 409, retry.text
    # The client cannot choose a checkpoint Run in a candidate request.
    response = client.post(f"/jobs/{parent}/sac-candidates", json={**requests[1],
        "idempotency_key": "injected-source", "source_job_id": parent})
    assert response.status_code == 422, response.text
    assert len(manager._orders.list_runs()) == before
