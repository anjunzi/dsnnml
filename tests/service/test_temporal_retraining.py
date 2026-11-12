"""Configuration-only temporal retraining must never inherit source progress."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_temporal_candidate_api import inline_runner
from tests.service.test_temporal_field_api import recipe, source, wait


def test_candidate_configuration_copy_removes_parent_but_explicit_fresh_rejects_it():
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.initialization import initialization_policies, validate_initialization
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.retraining import build_retraining_request
    from dsnnml.service.schemas import RetrainRequest

    graph = recipe()
    graph["nodes"][1]["parameters"]["incremental"] = {"parent_job_id": "parent", "reason": "candidate",
        "checkpoint_sha256": "a" * 64, "model_sha256": "b" * 64}
    model = ModelGraph.from_dict(graph)
    profile = GraphExecutionProfile.compile(model, ExecutionPlanner.build(model))
    assert initialization_policies(profile) == ["runtime_policy"]
    with pytest.raises(ValueError, match="fresh"):
        validate_initialization(profile, {"initialization_policy": "fresh", "order_id": "new-order"})
    order = {"name": "candidate", "order_id": "candidate-order", "recipe_snapshot": graph, "data_bindings": {}}
    request, provenance = build_retraining_request({"job_id": "candidate", "device": "cpu"}, order, RetrainRequest())
    assert "incremental" not in request.recipe_snapshot["nodes"][1]["parameters"]
    assert provenance["removed_parent_settings"] == ["network.incremental"]
    assert "incremental" in graph["nodes"][1]["parameters"]


@pytest.mark.parametrize("source_failed", [False, True])
def test_fresh_retraining_and_owned_retry(tmp_path, monkeypatch, source_failed):
    from dsnnml.models.reduction import PODReducer
    from dsnnml.service import temporal_ordinary_training as ordinary

    pod_fit, train, persist = PODReducer.fit, ordinary.train_temporal_coefficients, RunCheckpointStore.save
    fits, starts, saved = [], [], []
    fail_next = [source_failed]

    def counted(*args, **kwargs):
        fits.append(True)
        return pod_fit(*args, **kwargs)

    def observed(*args, **kwargs):
        starts.append((kwargs["training_id"], kwargs["resume"]))
        return train(*args, **kwargs)

    def injected(store, payload, **kwargs):
        result = persist(store, payload, **kwargs)
        saved.append((store.run_id, store.execution_fingerprint))
        if fail_next[0]:
            fail_next[0] = False
            raise RuntimeError("injected completed epoch failure")
        return result

    monkeypatch.setattr(PODReducer, "fit", counted)
    monkeypatch.setattr(ordinary, "train_temporal_coefficients", observed)
    monkeypatch.setattr(RunCheckpointStore, "save", injected)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=inline_runner())) as client:
        result = client.post("/production-orders", json={"name": "preset fresh", "recipe_snapshot": recipe(),
            "data_bindings": {"pod.snapshots": source(tmp_path).to_dict()}, "device": "cpu"})
        assert result.status_code == 202, result.text
        parent = result.json()["job_id"]
        assert wait(client, parent)["status"] == ("failed" if source_failed else "succeeded")
        before = {p: p.read_bytes() for p in (tmp_path / "jobs" / parent).rglob("*") if p.is_file()}
        # Fresh must not load even a failed source's perfectly usable epoch.
        fail_next[0] = True
        result = client.post(f"/jobs/{parent}/retrain", json={})
        assert result.status_code == 202, result.text
        fresh = result.json()["job_id"]
        assert wait(client, fresh)["status"] == "failed"
        assert starts[-1][1] is None and starts[-1][0] != starts[0][0]
        result = client.post(f"/jobs/{fresh}/retry", json={})
        assert result.status_code == 202, result.text
        retry = result.json()["job_id"]
        info = wait(client, retry)
        assert info["status"] == "succeeded", info.get("error")
        assert starts[-1][0] == starts[-2][0] and starts[-1][1]["completed_epoch"] == 1
        assert info["summary"]["resumed_from_epoch"] == 1
        assert info["summary"]["resume_source_job_id"] == fresh
        assert info["summary"]["configuration_source"]["kind"] == "configuration_only"
        result = client.post(f"/jobs/{parent}/retrain", json={})
        assert result.status_code == 202, result.text
        second = result.json()["job_id"]
        info = wait(client, second)
        assert info["status"] == "succeeded", info.get("error")
        assert info["summary"]["resumed_from_epoch"] == 0
        assert starts[-1][1] is None
        fingerprints = dict(saved)
        assert fingerprints[fresh] == fingerprints[retry]
        assert len({fingerprints[parent], fingerprints[fresh], fingerprints[second]}) == 3
        assert len(fits) == 3  # Each new order fits POD; retry does not.
        assert before == {p: p.read_bytes() for p in (tmp_path / "jobs" / parent).rglob("*") if p.is_file()}
