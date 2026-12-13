"""Public fresh/retrain and owned recovery; each fit is at most two CPU epochs."""

import copy
import json
import os

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_api import inline_runner
from tests.service.test_cnn_temporal_api import request_body as request_body
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import trained_source as trained_source


def test_public_fresh_retrain_and_interrupted_owned_retry(trained_source, request_body, monkeypatch):
    import dsnnml.service.cnn_temporal_training as training

    body = copy.deepcopy(request_body)
    body["device"] = os.environ.get("DSNNML_TEST_CUDA", "cpu")
    body["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = 2
    body["initialization_policy"] = "fresh"
    starts, fail = [], [False]
    fit, save = training.fit_cnn_temporal, RunCheckpointStore.save

    def observed(*args, **kwargs):
        resume = kwargs.get("resume")
        starts.append((kwargs.get("fresh_order_id"), None if resume is None else resume["completed_epoch"]))
        return fit(*args, **kwargs)

    def interrupted(store, payload, **kwargs):
        result = save(store, payload, **kwargs)
        if fail[0] and store.node_id == "cnn_temporal_lstm" and kwargs["completed_epoch"] == 1:
            fail[0] = False
            raise RuntimeError("injected failure after first durable epoch")
        return result

    monkeypatch.setattr(training, "fit_cnn_temporal", observed)
    monkeypatch.setattr(RunCheckpointStore, "save", interrupted)
    before = files(trained_source)
    with TestClient(create_app(jobs_dir=trained_source.parent, runner=inline_runner())) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        parent = response.json()["job_id"]
        assert _wait(client, parent)["status"] == "succeeded"
        assert starts[-1][1] is None and starts[-1][0]
        parent_order = starts[-1][0]
        fail[0] = True
        response = client.post(f"/jobs/{parent}/retrain", json={"idempotency_key": "fresh-copy"})
        assert response.status_code == 202, response.text
        fresh = response.json()["job_id"]
        assert _wait(client, fresh)["status"] == "failed"
        assert starts[-1][1] is None and starts[-1][0] != parent_order
        fresh_order = starts[-1][0]
        source_bytes = files(trained_source.parent / fresh)
        response = client.post(f"/jobs/{fresh}/retry", json={"idempotency_key": "owned-retry"})
        assert response.status_code == 202, response.text
        retry = response.json()["job_id"]
        info = _wait(client, retry)
        assert info["status"] == "succeeded", info
        assert info["device"] == body["device"]
        card = client.get(f"/jobs/{retry}/card").json()
        assert card["training"]["device"] == body["device"]
        assert card["training"]["resumed_from_epoch"] == 1
        assert starts[-1] == (fresh_order, 1)
        events = client.get(f"/jobs/{retry}/events").json()
        assert [event["epoch"] for event in events if event["event"] == "epoch"] == [2]
        assert client.get(f"/jobs/{retry}/model").status_code == 200
        inspected = client.post(f"/jobs/{retry}/cnn-temporal-artifacts/validate")
        assert inspected.status_code == 200 and inspected.json()["status"] == "files_verified", inspected.text
        assert not inspected.json()["cleanup_allowed"]
        count = len(starts)
        repeated = client.post(f"/jobs/{parent}/retrain", json={"idempotency_key": "fresh-copy"})
        assert repeated.status_code == 202, repeated.text
        assert repeated.json()["job_id"] == retry  # The same order's latest Run.
        assert repeated.json()["order_id"] == fresh_order
        assert len(starts) == count
        assert files(trained_source.parent / fresh) == source_bytes
        runtime = json.loads((trained_source.parent / retry / "cnn_temporal_runtime.json").read_text(encoding="utf-8"))
        assert runtime["initialization"]["order_id"] == fresh_order
    assert files(trained_source) == before


def test_default_and_fresh_retraining_use_spawned_nodes(trained_source, request_body):
    body = copy.deepcopy(request_body)
    body["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = 1
    before = files(trained_source)
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        preview = client.post("/model-graphs/validate", json={"graph": body["recipe_snapshot"]})
        assert preview.status_code == 200, preview.text
        modes = {m["operation"]: m for m in preview.json()["training_capabilities"]["modes"]}
        assert "fresh" in modes["new_training"]["initialization_policies"]
        assert modes["retrain"]["status"] == "conditional"
        assert any("不重新训练CNN" in text for text in modes["retrain"]["requirements_zh"])
        initial = client.post("/production-orders", json=body)
        assert initial.status_code == 202, initial.text
        parent = initial.json()["job_id"]
        assert _wait(client, parent)["status"] == "succeeded"
        original = json.loads((trained_source.parent / parent / "cnn_temporal_runtime.json").read_text(encoding="utf-8"))
        assert "initialization" not in original
        response = client.post(f"/jobs/{parent}/retrain", json={})
        assert response.status_code == 202, response.text
        fresh = response.json()["job_id"]
        info = _wait(client, fresh)
        assert info["status"] == "succeeded", info
        root = trained_source.parent / fresh
        runtime = json.loads((root / "cnn_temporal_runtime.json").read_text(encoding="utf-8"))
        assert runtime["initialization"]["order_id"] == response.json()["order_id"]
        stages = [json.loads(p.read_text(encoding="utf-8")) for p in (root / "stages").glob("*.json")]
        assert len(stages) == 2
        assert all(s["execution_runtime"]["executor"] == "node_process" for s in stages)
        events = client.get(f"/jobs/{fresh}/events").json()
        starts = [e for e in events if e["event"] == "run_start"]
        assert starts[-1]["resumed_from_epoch"] == 0
        inspected = client.post(f"/jobs/{fresh}/cnn-temporal-artifacts/validate")
        assert inspected.status_code == 200 and inspected.json()["status"] == "files_verified", inspected.text
    assert files(trained_source) == before
