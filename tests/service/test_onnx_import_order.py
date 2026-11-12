"""Registered import orders through manager, real runner and cross-Run retry."""

import copy
import shutil

import onnx  # noqa: F401 -- native import order
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.onnx_initialization_store import OnnxInitializationStore
from dsnnml.training.onnx_cnn_mapping import mapped_state_digest
from tests.service import test_onnx_initialization_store as fixtures
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_resume_api import _inline_runner
from tests.training.test_onnx_training_probe import dataset


@pytest.fixture(scope="module")
def registration(tmp_path_factory, request):
    return fixtures.create_registration(tmp_path_factory.mktemp("order-import"), getattr(request, "param", 2))


def order_for(tmp_path, registration):
    source, registered = registration
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    shutil.copytree(source.root, jobs / ".onnx-initializations")
    store = OnnxInitializationStore(jobs / ".onnx-initializations")
    registered = store.get(registered["artifact"]["artifact_id"])
    profile, order = fixtures.order_for(tmp_path, registered)
    recipe = profile.graph.to_dict()
    recipe["nodes"][0]["parameters"].update(epochs=2, batch_size=2, lr=.001, seed=17)
    _, request = dataset(tmp_path, registered["target"])
    order.update(name="Registered import", recipe_snapshot=recipe,
                 data_bindings={"cnn.training_data": request["training_data"]}, acceptance_criteria=[])
    return jobs, order


@pytest.mark.parametrize("registration", [1, 2, 3], indirect=True)
@pytest.mark.parametrize("stop_epoch", [1, 2], ids=["partial-epoch", "final-epoch"])
def test_registered_import_failure_retry_and_continuous_weights(tmp_path, registration, request, stop_epoch):
    assert registration[1]["target"]["component_definition"]["architecture"]["spatial_dimension"] == request.node.callspec.params["registration"]
    jobs, order = order_for(tmp_path, registration)
    # Recovery now requires real service-owned launch identities. Do not invent
    # credentials for the old inline test double; fail an actual gated node.
    from tests.service.test_onnx_import_hard_exit import _runner

    marker = tmp_path / "epoch-exit.json"
    app = create_app(jobs_dir=jobs, runner=_runner(marker, "epoch" + str(stop_epoch)))
    with TestClient(app) as client:
        response = client.post("/production-orders", json=order)
        assert response.status_code == 202, response.text
        source = response.json()
        failed = _wait(client, source["job_id"])
        assert failed["status"] == "failed" and marker.exists(), failed
    # Restart the service and use its actual default node-process executor.
    app = create_app(jobs_dir=jobs)
    with TestClient(app) as client:
        response = client.post("/jobs/" + source["job_id"] + "/retry", json={"reason": "test recovery", "idempotency_key": "import-retry"})
        assert response.status_code == 202, response.text
        retry_id = response.json()["job_id"]
        restored = _wait(client, retry_id)
        assert restored["status"] == "succeeded", restored.get("error")
        assert restored["summary"]["resumed_from_epoch"] == stop_epoch
        assert restored["summary"]["resume_source_job_id"] == source["job_id"]
        assert restored["summary"]["initialization_policy"] == "import_onnx"
        assert restored["summary"]["initialization_scope"] == "production_order"
        stage = client.get("/jobs/" + retry_id + "/stages").json()[0]
        assert stage["execution_runtime"]["executor"] == "node_process"
        events = client.get("/jobs/" + retry_id + "/events")
        assert events.status_code == 200, events.text
        # A final-epoch checkpoint must proceed to delivery without replaying
        # training epochs; a partial checkpoint runs only the remaining epoch.
        assert [event["epoch"] for event in events.json() if event["event"] == "epoch"] == list(range(stop_epoch + 1, 3))
        replay = client.post("/jobs/" + source["job_id"] + "/retry", json={"reason": "test recovery", "idempotency_key": "import-retry"})
        assert replay.status_code == 202 and replay.json()["job_id"] == retry_id
        baseline = copy.deepcopy(order)
        baseline["order_id"] = "continuous-import"
        submitted = client.post("/production-orders", json=baseline)
        assert submitted.status_code == 202, submitted.text
        reference = submitted.json()
        assert _wait(client, reference["job_id"])["status"] == "succeeded"
        def weights(run_id):
            return torch.load(jobs / run_id / "cnn/cnn_field.pt", map_location="cpu", weights_only=True)["state_dict"]
        assert mapped_state_digest(weights(retry_id)) == mapped_state_digest(weights(reference["job_id"]))


def test_unregistered_reference_is_rejected_before_order_or_job(tmp_path, registration):
    jobs, order = order_for(tmp_path, registration)
    order["initialization_source"]["artifact"]["version"] = "forged"
    app = create_app(jobs_dir=jobs, runner=_inline_runner())
    with TestClient(app):
        with pytest.raises(ValueError, match="与服务登记或实际制品不一致"):
            app.state.manager.submit_production_order(order=order, device="cpu")
        assert app.state.manager.list() == [] and app.state.manager.list_orders() == []


def test_retry_rejects_corrupted_registration_without_new_run(tmp_path, registration):
    jobs, order = order_for(tmp_path, registration)
    from tests.service.test_onnx_import_hard_exit import _runner

    app = create_app(jobs_dir=jobs, runner=_runner(tmp_path / "registered-exit.json", "epoch1"))
    with TestClient(app) as client:
        accepted = client.post("/production-orders", json=order)
        assert accepted.status_code == 202, accepted.text
        run_id = accepted.json()["job_id"]
        assert _wait(client, run_id)["status"] == "failed"
        before = client.get("/jobs").json()
        reference = order["initialization_source"]["artifact"]
        (jobs / ".onnx-initializations" / reference["artifact_id"] / "initialization.zip").write_bytes(b"damaged")
        rejected = client.post("/jobs/" + run_id + "/retry", json={"idempotency_key": "blocked"})
        assert rejected.status_code == 422, rejected.text
        assert rejected.json()["error"]["code"] == "ONNX_INITIALIZATION_INVALID"
        assert rejected.json()["error"]["location"]["field"] == "initialization_source"
        assert client.get("/jobs").json() == before
