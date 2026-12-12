"""Valid outside-scope orders retain local delivery under configured S3 output."""

import hashlib

import onnx  # noqa: F401 -- native import order
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from tests.service.test_cnn_api import _wait
from tests.service.test_lstm_designed_chain import request
from tests.service.test_s3_publication_service_cpu import output_service


def test_valid_custom_candidate_stays_local_after_published_parent(tmp_path):
    from tests.service.test_lstm_candidate_api import _body

    outputs, sdk = output_service()
    sdk.fail_card_once = False
    body = request(tmp_path)
    body.update(initialization_policy="fresh", device="cpu")
    body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    jobs = tmp_path / "jobs"
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    repository = ProductionOrderRepository(jobs)
    try:
        with TestClient(create_app(jobs_dir=jobs, runner=runner, s3_outputs=outputs)) as api:
            response = api.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            parent = response.json()["job_id"]
            completed = _wait(api, parent)
            assert completed["status"] == "succeeded" and completed["publication"]["status"] == "succeeded", completed
            assert len(sdk.objects) == 3
            remote, writes = dict(sdk.objects), list(sdk.puts)
            original = repository.get_run_with_order(parent)
            files = {p.relative_to(jobs / parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in (jobs / parent).rglob("*") if p.is_file()}
            candidate = _body(tmp_path)
            candidate.update(epochs=1, idempotency_key="custom-local-candidate")
            checked = api.post(f"/jobs/{parent}/candidates/validate", json=candidate)
            assert checked.status_code == 200 and checked.json()["eligible"], checked.text
            response = api.post(f"/jobs/{parent}/candidates", json=candidate)
            assert response.status_code == 202, response.text
            child = response.json()["job_id"]
            result = _wait(api, child)
            assert result["status"] == "succeeded", result
            assert not result.get("publication")
            assert result["summary"]["incremental"]["parent_job_id"] == parent
            assert not result["summary"]["incremental"]["auto_publish"]
            assert (jobs / child / "onnx/blackbox_step.onnx").is_file()
            assert not any(k.startswith("s3_publication") for k in repository.get_run(child))
            assert repository.get_run_with_order(parent) == original
            assert {p.relative_to(jobs / parent).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in (jobs / parent).rglob("*") if p.is_file()} == files
            assert sdk.objects == remote and sdk.puts == writes
    finally:
        outputs.store.close()


def test_schema_valid_control_reference_does_not_authorize_lstm_output_or_training(tmp_path):
    from dsnnml.service.cnn_control_schemas import CNNTrainingControl

    outputs, sdk = output_service()
    body = request(tmp_path)
    body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 4
    control = dict(node_id="network", budget_seconds=30,
        control=dict(warmup=1, interval=1, minimum=.00001, maximum=.01, fallback="stop"),
        policy_reference=dict(policy_id="unapproved-test-reference", policy_version="1",
            policy_sha256="0" * 64, target_component="CNNFieldEncoder",
            architecture_sha256="1" * 64, initial_sha256="2" * 64, qualification_version="test-1"))
    body["training_control"] = CNNTrainingControl.model_validate(control).model_dump()
    try:
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_outputs=outputs)) as api:
            response = api.post("/production-orders", json=body)
            assert response.status_code == 422, response.text
            assert api.get("/jobs").json()["jobs"] == []
            assert not sdk.objects and not sdk.puts
    finally:
        outputs.store.close()


def test_output_cli_help_names_controlled_custom_scope_without_starting_service():
    import os
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-B", "-m", "scripts.serve", "--help"],
        env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True, text=True, encoding="utf-8", timeout=15)
    assert result.returncode == 0, result.stderr
    assert "受控自定义" in result.stdout and "CPU/fresh" in result.stdout


def test_valid_custom_lstm_pinn_combination_stays_local(tmp_path):
    from tests.service.test_lstm_custom_physics_api import request as physics_request

    outputs, sdk = output_service()
    sdk.fail_card_once = False
    body = physics_request(tmp_path)
    body.update(initialization_policy="fresh", device="cpu")
    network = next(node for node in body["recipe_snapshot"]["nodes"] if node["component"] == "LSTMBlackbox")
    network["parameters"]["epochs"] = 1
    jobs = tmp_path / "jobs"
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    try:
        with TestClient(create_app(jobs_dir=jobs, runner=runner, s3_outputs=outputs)) as api:
            response = api.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            job = response.json()["job_id"]
            result = _wait(api, job)
            assert result["status"] == "succeeded", result
            assert not result.get("publication")
            assert result["summary"]["pinn_enabled"] is True
            card = api.get(f"/jobs/{job}/card").json()
            assert card["physics"]["pinn_enabled"] is True
            assert set(card["physics"]["constraint_residuals"]) == {"temperature_bound", "mass_conservation"}
            assert (jobs / job / "onnx/blackbox_step.onnx").is_file()
            assert not any(k.startswith("s3_publication") for k in ProductionOrderRepository(jobs).get_run(job))
            assert not sdk.objects and not sdk.puts
    finally:
        outputs.store.close()
