"""Repeated delivery failures retain the declared import lineage through HTTP."""

import copy
import json

import onnx  # noqa: F401 -- native import order
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml._paths import io_path
from dsnnml.service.app import create_app
from dsnnml.service.onnx_initialization_store import OnnxInitializationStore
from tests.service.test_cnn_api import _wait
from tests.service.test_onnx_import_hard_exit import _model_state, _preserved_files, _runner
from tests.service.test_onnx_import_order import order_for
from tests.service.test_onnx_initialization_store import create_registration


@pytest.fixture(scope="module")
def registration(tmp_path_factory, request):
    if isinstance(request.param, tuple):
        mode, dimension = request.param
        return create_fixed_registration(tmp_path_factory.mktemp("generation-" + mode), dimension, mode == "flat")
    return create_registration(tmp_path_factory.mktemp("generation-import"), request.param)


def create_fixed_registration(directory, dimension, flattened):
    from tests.service.test_onnx_flattened_api import registration_body as flat_body
    from tests.service.test_onnx_normalized_api import registration_body as grid_body

    body = (flat_body if flattened else grid_body)(directory, dimension)
    jobs = directory / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/onnx-initializations", json=body)
        assert response.status_code == 201, response.text
        registered = response.json()
        assert registered["normalization"] == "fixed_source_constants"
        assert (registered["input_layout"] is not None) == flattened
        assert client.get("/jobs").json()["jobs"] == []
    return OnnxInitializationStore(jobs / ".onnx-initializations"), registered


@pytest.mark.parametrize("registration,damage_latest", [(1, False), (2, False), (3, False), (2, True),
                         pytest.param(("grid", 1), False, id="grid-1"),
                         pytest.param(("grid", 2), False, id="grid-2"),
                         pytest.param(("grid", 3), False, id="grid-3"),
                         pytest.param(("grid", 2), True, id="grid-damaged"),
                         pytest.param(("flat", 1), False, id="flat-1"),
                         pytest.param(("flat", 2), False, id="flat-2"),
                         pytest.param(("flat", 3), False, id="flat-3"),
                         pytest.param(("flat", 2), True, id="flat-damaged")],
                         indirect=["registration"])
def test_three_delivery_failures_then_fourth_run_preserves_ancestors(tmp_path, registration, damage_latest):
    jobs, order = order_for(tmp_path, registration)
    registered = registration[1]
    order["initialization_source"].update(contract=registered["artifact"]["metadata"]["contract_id"],
        normalization=registered.get("normalization", "identity_preserve_source_semantics"))
    package = jobs / ".onnx-initializations" / registered["artifact"]["artifact_id"] / "initialization.zip"
    original_package = package.read_bytes()
    ancestors, preserved = [], {}
    for attempt, window in enumerate(("export_write", "partial_publish", "before_receipt"), start=1):
        marker = tmp_path / f"exit-{attempt}.json"
        with TestClient(create_app(jobs_dir=jobs, runner=_runner(marker, window))) as client:
            if ancestors:
                request = {"idempotency_key": f"generation-{attempt}"}
                response = client.post("/jobs/" + ancestors[-1]["job_id"] + "/retry", json=request)
            else:
                response = client.post("/production-orders", json=order)
            assert response.status_code == 202, response.text
            identifier = response.json()["job_id"]
            failed = _wait(client, identifier)
            assert failed["status"] == "failed" and "exitcode=73" in str(failed), failed
            assert failed["attempt"] == attempt
            events = client.get("/jobs/" + identifier + "/events").json()
            assert [event["epoch"] for event in events if event["event"] == "epoch"] == ([1, 2] if attempt == 1 else [])
            if ancestors:
                start = next(event for event in events if event["event"] == "run_start")
                assert start["resumed_from_epoch"] == 2
                assert start["resume_source_job_id"] == ancestors[-1]["job_id"]
                assert failed["source_job_id"] == ancestors[-1]["job_id"]
                assert failed["root_job_id"] == ancestors[0]["job_id"]
                replay = client.post("/jobs/" + ancestors[-1]["job_id"] + "/retry", json=request)
                assert replay.status_code == 202 and replay.json()["job_id"] == identifier
            assert client.get("/jobs/" + identifier + "/model").status_code == 409
            ancestors.append(failed)
        assert json.loads(marker.read_text())["run_id"] == identifier
        preserved[identifier] = _preserved_files(jobs / identifier)
        assert any(name.endswith("-resume.json") for name in preserved[identifier])
        assert {key: _preserved_files(jobs / key) for key in preserved} == preserved
        assert package.read_bytes() == original_package

    if damage_latest:
        latest = ancestors[-1]["job_id"]
        pointers = list((jobs / latest / "checkpoints/in_progress").glob("*-resume.json"))
        assert len(pointers) == 1
        manifest = json.loads(io_path(pointers[0]).read_text(encoding="utf-8"))
        checkpoint = pointers[0].parent / manifest["checkpoint_file"]
        raw = io_path(checkpoint).read_bytes()
        io_path(checkpoint).write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
        preserved[latest] = _preserved_files(jobs / latest)

    with TestClient(create_app(jobs_dir=jobs)) as client:
        source = ancestors[-1]["job_id"]
        if registered.get("normalization") == "fixed_source_constants":
            from dsnnml.service.onnx_process_authority import FIELD
            from dsnnml.service.order_repository import ProductionOrderRepository

            repository = ProductionOrderRepository(jobs)
            oldest = ancestors[0]["job_id"]
            original = repository.get_run_with_order(oldest)["run"]
            unproven = copy.deepcopy(original)
            unproven.pop(FIELD)
            before = client.get("/jobs").json()
            try:
                # Storage fault on this fixture's actual oldest authority only.
                # Restoring its saved real record is not backfilling old Runs.
                with repository._connect() as connection:
                    connection.execute("UPDATE training_runs SET status_json = ? WHERE job_id = ?",
                                       (json.dumps(unproven), oldest))
                denied = client.post("/jobs/" + source + "/retry/validate", json={})
                assert denied.status_code == 200 and not denied.json()["eligible"]
                assert denied.json()["issues"][0]["code"] == "ONNX_RECOVERY_NOT_READY"
                rejected = client.post("/jobs/" + source + "/retry", json={"idempotency_key": "unproven-ancestor"})
                assert rejected.status_code == 409 and "ONNX_RECOVERY_NOT_READY" in rejected.text
                assert client.get("/jobs").json() == before
                assert {key: _preserved_files(jobs / key) for key in preserved} == preserved
            finally:
                with repository._connect() as connection:
                    connection.execute("UPDATE training_runs SET status_json = ? WHERE job_id = ?",
                                       (json.dumps(original), oldest))
        request = {"idempotency_key": "generation-4"}
        preview = client.post("/jobs/" + source + "/retry/validate", json=request)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert preview.json()["checkpoint_eligibility"] == "not_evaluated"
        response = client.post("/jobs/" + source + "/retry", json=request)
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        restored = _wait(client, target)
        if damage_latest:
            assert restored["status"] == "failed" and "checkpoint" in restored["error"], restored
            assert not [event for event in client.get("/jobs/" + target + "/events").json() if event["event"] == "epoch"]
            assert client.get("/jobs/" + target + "/model").status_code == 409
            assert restored["source_job_id"] == source and restored["root_job_id"] == ancestors[0]["job_id"]
            # Intact older generations do not authorize fallback past a damaged
            # direct source; no source is rewritten to manufacture eligibility.
            assert {identifier: _preserved_files(jobs / identifier) for identifier in preserved} == preserved
            assert package.read_bytes() == original_package
            return
        assert restored["status"] == "succeeded" and restored["attempt"] == 4, restored
        assert restored["source_job_id"] == source and restored["root_job_id"] == ancestors[0]["job_id"]
        assert restored["summary"]["resumed_from_epoch"] == 2
        assert restored["summary"]["resume_source_job_id"] == source
        assert restored["summary"]["initialization_policy"] == "import_onnx"
        assert not [event for event in client.get("/jobs/" + target + "/events").json() if event["event"] == "epoch"]
        model = client.get("/jobs/" + target + "/model")
        assert model.status_code == 200
        assert client.post("/jobs/" + source + "/retry", json=request).json()["job_id"] == target
        assert len(client.get("/jobs").json()["jobs"]) == 4
        for ancestor in ancestors:
            assert client.get("/jobs/" + ancestor["job_id"]).json() == ancestor
            assert client.get("/jobs/" + ancestor["job_id"] + "/model").status_code == 409
        baseline = copy.deepcopy(order)
        baseline["order_id"] = "continuous-generation-import"
        response = client.post("/production-orders", json=baseline)
        assert response.status_code == 202, response.text
        reference = response.json()["job_id"]
        assert _wait(client, reference)["status"] == "succeeded"
        continuous = client.get("/jobs/" + reference + "/model")
        assert continuous.status_code == 200
        assert _model_state(model.content) == _model_state(continuous.content)
        identity = client.get("/jobs/" + target + "/card").json()["training"]["initialization"]
        assert identity["normalization"] == order["initialization_source"]["normalization"]
        if identity["normalization"] == "fixed_source_constants":
            assert identity["normalization_sha256"] == registered["normalization_sha256"]
            assert identity["loss"] == "source_normalized_output_mse"
            checkpoint = torch.load(jobs / target / "cnn/cnn_field.pt", map_location="cpu", weights_only=True)
            assert [checkpoint[key].tolist() for key in ("input_mean", "input_scale", "output_mean", "output_scale")] == [
                [2., -3.], [.5, 4.], [10., -20.], [2., .25]]
        if registered.get("input_layout") is not None:
            assert identity["input_layout"] == registered["input_layout"]
            assert identity["input_layout_sha256"] == registered["input_layout_sha256"]
    assert {identifier: _preserved_files(jobs / identifier) for identifier in preserved} == preserved
    assert package.read_bytes() == original_package
