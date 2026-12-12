"""Fixed-basis multi-object S3 identification through production HTTP APIs."""

import hashlib
import json
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.s3_service_config import load_s3_config
from examples.pod_identification_preflight.prepare_request import build_request
from tests.service.s3_https_fixture import s3_https_fixture
from tests.service.test_s3_https_transport import connect
from tests.service.test_s3_pod_projection import CREDENTIALS
from tests.service.test_s3_pod_stage_retry import failed_delivery
from tests.service.test_s3_production_inputs import terminal


def extend_unique_training(request, root, total_ports, *, remote=False):
    """Tiny distinct trajectories, never copied bytes or repeated source IDs."""
    import numpy as np

    bindings = request["data_bindings"]
    node = request["recipe_snapshot"]["nodes"][0]
    metadata = bindings["identify.training_0"]["metadata"]
    for index in range(1, total_ports - 2):
        port = "training_" + str(index)
        if "identify." + port in bindings:
            continue
        controls = np.array([[0.], [2.], [-1.]])
        values, outputs = [1. + index * .125], []
        for control in controls[:, 0]:
            outputs.append([2 * values[-1] + .4 * control + 7])
            values.append(.8 * values[-1] + .5 * control + .2)
        path = root / (port + ".npz")
        assert not path.exists()
        np.savez(path, states=np.column_stack((np.array(values) + 3, np.full(4, -2.))),
                 controls=controls, outputs=np.array(outputs), times_seconds=np.arange(4) * .25)
        ref = ArtifactRef.from_local_file("synthetic-limit-" + port, path, kind="dataset", format="npz",
            version="synthetic-limit-v1", metadata={**deepcopy(metadata), "group_id": "synthetic-limit-" + port}).to_dict()
        if remote:
            ref["uri"] = "s3://test-bucket/data/" + port + ".npz?versionId=v1"
        node["input_ports"].append(port)
        bindings["identify." + port] = ref
    assert len(bindings) == total_ports
    for field in ("artifact_id", "uri", "checksum"):
        assert len({ref[field] for ref in bindings.values()}) == total_ports


@contextmanager
def approved_identification(root, *, trajectories_per_role=1, before_approval=None):
    build_request(root / "data", trajectories_per_role=trajectories_per_role)
    request = json.loads((root / "data/production-order.json").read_text("utf-8"))
    request.update(initialization_policy="runtime_policy", idempotency_key="s3-identification-synthetic")
    if before_approval is not None:
        before_approval(request)
    with s3_https_fixture(root) as fixture, connect(
            fixture, max_object_bytes=1024 * 1024, write_prefixes=()) as store:
        approved = []
        for name, ref in request["data_bindings"].items():
            content = ArtifactRef.from_value(ref).local_path().read_bytes()
            key = "data/" + name.split(".")[1] + ".npz"
            fixture.seed(key, content, "v1")
            ref["uri"] = "s3://test-bucket/" + key + "?versionId=v1"
            approved.append({"artifact": ref, "size_bytes": len(content)})
        raw = {"schema_version": "s3-production-service-v1", "profile": asdict(store.profile),
               "cache_root": str(root / "cache"), "approved_sources": approved}
        path = root / "service.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        config = load_s3_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with config.open_inputs(prepare=True, **CREDENTIALS) as inputs:
            yield request, config, inputs, fixture


@pytest.mark.parametrize("trajectories_per_role", [1, 2])
def test_s3_identification_preflight_fit_bundle_and_reopen(tmp_path, trajectories_per_role):
    with approved_identification(tmp_path, trajectories_per_role=trajectories_per_role) as (request, _, inputs, _):
        jobs = tmp_path / "jobs"
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            preview = api.post("/production-orders/validate", json=request)
            assert preview.status_code == 200 and preview.json()["submission_ready"], preview.text
            assert api.get("/jobs").json()["jobs"] == []
            response = api.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            job = response.json()["job_id"]
            result = terminal(api, job)
            assert result["status"] == "succeeded", result
            order = api.get(f"/production-orders/{response.json()['order_id']}").json()["order"]
            evidence = order["s3_input_binding"]
            assert evidence["contract"] == "s3-production-input-bindings-v4"
            assert len(evidence["bindings"]) == 1 + 2 * trajectories_per_role
            for entry in evidence["bindings"]:
                assert entry["source"] == request["data_bindings"][entry["binding_name"]]
            card = api.get(f"/jobs/{job}/card").json()
            assert card["training"]["mode"] == "discrete_affine_least_squares"
            assert card["training"]["training_performed"] is True
            assert card["training"]["basis_fitted"] is False and card["training"]["optimizer_used"] is False
            assert card["evaluation"]["summary"]["evaluation_trajectory_count"] == trajectories_per_role
            assert card["evaluation"]["summary"]["max_output_relative_l2"] < 1e-10
            bundle = api.get(f"/jobs/{job}/bundle")
            assert bundle.status_code == 200
            assert hashlib.sha256(bundle.content).hexdigest() == card["evaluation"]["report"]["artifact_sha256"]
            assert api.post(f"/jobs/{job}/retrain", json={"initialization_policy": "fresh", "idempotency_key": "unsupported"}).status_code == 422
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            replay = api.post("/production-orders", json=request)
            assert replay.status_code == 202 and replay.json()["idempotent_replay"]
            assert replay.json()["job_id"] == job


@pytest.mark.parametrize("role", ["basis", "training_0", "evaluation_0"])
@pytest.mark.parametrize("fault", ["version", "permission", "cache"])
def test_each_identification_source_requires_approval_and_original_bytes(tmp_path, role, fault):
    with approved_identification(tmp_path) as (request, _, inputs, fixture):
        ref = request["data_bindings"]["identify." + role]
        if fault == "version":
            ref["version"] = "unapproved-version"
        elif fault == "permission":
            fixture.deny_prefix = "data/" + role + ".npz"
        else:
            for path in (tmp_path / "cache").rglob("mapping.json"):
                if json.loads(path.read_text("utf-8"))["source"]["artifact_id"] == ref["artifact_id"]:
                    (path.parent / "payload.npz").write_bytes(b"synthetic damaged input")
        before = {str(p): p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            preview = api.post("/production-orders/validate", json=request)
            assert preview.status_code == 200 and not preview.json()["submission_ready"]
            assert api.post("/production-orders", json=request).status_code == 422
            assert api.get("/jobs").json()["jobs"] == []
        assert before == {str(p): p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}


@pytest.mark.parametrize("fault", ["fresh", "onnx", "mixed", "role", "missing", "gap", "too_many", "parameters"])
def test_identification_s3_contract_and_object_limits_not_relaxed(tmp_path, fault):
    with approved_identification(tmp_path) as (request, _, inputs, _):
        bindings, node = request["data_bindings"], request["recipe_snapshot"]["nodes"][0]
        if fault == "fresh":
            request["initialization_policy"] = "fresh"
        elif fault == "onnx":
            request["requested_delivery_format"] = "onnx"
        elif fault == "mixed":
            bindings["identify.basis"]["uri"] = (tmp_path / "data/basis.npz").as_uri()
        elif fault == "role":
            bindings["identify.training_0"]["metadata"]["role"] = "evaluation"
        elif fault == "missing":
            bindings.pop("identify.evaluation_0")
        elif fault == "gap":
            node["input_ports"][1] = "training_2"
            bindings["identify.training_2"] = bindings.pop("identify.training_0")
        elif fault == "parameters":
            node["parameters"]["epochs"] = 1
        else:
            extend_unique_training(request, tmp_path / "data", 33, remote=True)
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            response = api.post("/production-orders", json=request)
            assert response.status_code == 422, response.text
            if fault == "too_many":
                assert response.json()["error"]["code"] == "S3_INPUT_NOT_READY"
                assert "共3至32个端口" in response.json()["error"]["message"]
            assert api.get("/jobs").json()["jobs"] == []


def test_identification_32_distinct_objects_preflight_then_33_refused_before_access(tmp_path):
    def prepare_32(request):
        extend_unique_training(request, tmp_path / "data", 32)

    with approved_identification(tmp_path, before_approval=prepare_32) as (request, _, inputs, fixture):
        cache_before = {str(p): p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}
        with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
            checked = api.post("/production-orders/validate", json=request)
            assert checked.status_code == 200 and checked.json()["submission_ready"], checked.text
            assert not checked.json()["side_effects"]
            assert api.get("/jobs").json()["jobs"] == []
            extend_unique_training(request, tmp_path / "data", 33, remote=True)
            accesses = len(fixture.requests)
            checked = api.post("/production-orders/validate", json=request)
            assert checked.status_code == 200 and not checked.json()["submission_ready"], checked.text
            assert any(item["code"] == "S3_INPUT_NOT_READY" and "共3至32个端口" in item["message"]
                       for item in checked.json()["error_items"]), checked.text
            response = api.post("/production-orders", json=request)
            assert response.status_code == 422 and response.json()["error"]["code"] == "S3_INPUT_NOT_READY", response.text
            assert "共3至32个端口" in response.json()["error"]["message"]
            assert api.get("/jobs").json()["jobs"] == []
            assert api.get("/production-orders").json()["orders"] == []
            assert len(fixture.requests) == accesses
            # Keep the same extra unapproved source, but remove only the count
            # violation. Its independent approval failure must now be visible.
            request["recipe_snapshot"]["nodes"][0]["input_ports"].remove("training_30")
            request["data_bindings"]["identify.training_29"] = request["data_bindings"].pop("identify.training_30")
            assert len(request["data_bindings"]) == 32
            response = api.post("/production-orders", json=request)
            assert response.status_code == 422 and response.json()["error"]["code"] == "S3_INPUT_NOT_READY", response.text
            assert response.json()["error"]["message"] == "S3固定引用尚未由维护者登记，或与受审来源不一致。"
            assert api.get("/jobs").json()["jobs"] == []
            assert api.get("/production-orders").json()["orders"] == []
        assert cache_before == {str(p): p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}


@pytest.mark.parametrize("fault", ["shared_group", "duplicate_trajectory", "rank_deficient"])
def test_storage_approval_never_replaces_identification_numerical_checks(tmp_path, fault):
    def mutate(request):
        refs = request["data_bindings"]
        training, evaluation = refs["identify.training_0"], refs["identify.evaluation_0"]
        if fault == "shared_group":
            evaluation["metadata"]["group_id"] = training["metadata"]["group_id"]
        elif fault == "duplicate_trajectory":
            evaluation["uri"], evaluation["checksum"] = training["uri"], training["checksum"]
        else:
            import numpy as np

            path = ArtifactRef.from_value(training).local_path()
            np.savez(path, states=np.array([[4., -2.]] * 4), controls=np.zeros((3, 1)),
                     outputs=np.ones((3, 1)), times_seconds=np.arange(4) * .25)
            training["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    with approved_identification(tmp_path, before_approval=mutate) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        preview = api.post("/production-orders/validate", json=request)
        assert preview.status_code == 200 and not preview.json()["submission_ready"], preview.text
        assert api.get("/jobs").json()["jobs"] == []
        response = api.post("/production-orders", json=request)
        assert response.status_code in (202, 422), response.text
        if response.status_code == 202:
            job = response.json()["job_id"]
            assert terminal(api, job)["status"] == "failed"
            assert api.get(f"/jobs/{job}/bundle").status_code == 409


def test_s3_identification_incomplete_stage_never_falls_back_to_refitting(tmp_path, monkeypatch):
    with approved_identification(tmp_path) as (request, _, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = failed_delivery(api, request, monkeypatch)
        root = tmp_path / "jobs" / source
        next((root / "stages").glob("*.json")).unlink()  # Synthetic missing direct-stage evidence.
        before = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
        preview = api.post(f"/jobs/{source}/retry/validate", json={})
        assert preview.status_code == 200 and not preview.json()["eligible"]
        assert preview.json()["issues"][0]["code"] == "POD_IDENTIFICATION_RECOVERY_NOT_READY"
        response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "not-yet-qualified"})
        assert response.status_code == 409 and response.json()["error"]["code"] == "POD_IDENTIFICATION_RECOVERY_NOT_READY"
        assert len(api.get("/jobs").json()["jobs"]) == 1
        assert before == {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_bounded_identification_acceptance_does_not_use_epoch_training(tmp_path):
    from scripts.s3_production_acceptance import verify_production_input

    with approved_identification(tmp_path, trajectories_per_role=2) as (request, config, _, _):
        report = verify_production_input(config, request, tmp_path / "acceptance", credentials=CREDENTIALS)
        assert report["status"] == "passed" and report["training_performed"] is True
        assert report["basis_fitted"] is False and report["optimizer_used"] is False
        assert "training_epochs" not in report and report["retry_qualified"] is False
