"""Fixed source statistics in immutable orders and native CNN execution."""

import copy
import hashlib
import json
from pathlib import Path

import onnx  # noqa: F401 -- Windows native import ordering
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.onnx_initialization import plan_import_initialization
from dsnnml.models.cnn_designed import build_cnn_model
from dsnnml.service.app import create_app
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.cnn_onnx_initialization import initialize_model
from dsnnml.service.onnx_initialization_store import OnnxInitializationStore
from dsnnml.training.onnx_cnn_mapping import mapped_state_digest
from dsnnml.training.onnx_initialization import build_initialization
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_onnx_initialization import context_for
from tests.service.test_onnx_initialization_preview import setup_order
from tests.training.test_onnx_cnn_mapping import target
from tests.training.test_onnx_cnn_normalization import normalized_source
from tests.training.test_onnx_training_probe import dataset

NORMALIZED = "onnx-cnn-normalized-initialization-v1"


def normalized_order(tmp_path, parameters, package=b"not-a-verified-package"):
    profile, order, path = setup_order(tmp_path, (package, {}, parameters))
    source = order["initialization_source"]
    source.update(contract=NORMALIZED, normalization="fixed_source_constants")
    source["artifact"]["metadata"] = {"contract_id": NORMALIZED}
    return profile, order, path


def test_normalized_order_identity_requires_the_paired_source_contract(tmp_path):
    profile, order, _ = normalized_order(tmp_path, target())
    before = copy.deepcopy(order)
    plan = plan_import_initialization(profile, order)
    assert order == before and not plan["training_ready"]
    assert plan["contract"] == "onnx-order-normalized-initialization-v1"
    assert plan["source"]["normalization"] == "fixed_source_constants"
    changed = copy.deepcopy(order)
    changed["order_id"] = "different-order"
    assert plan_import_initialization(profile, changed)["initialization_sha256"] != plan["initialization_sha256"]
    for field, wrong in (("contract", "onnx-cnn-initialization-v1"),
                         ("normalization", "identity_preserve_source_semantics")):
        changed = copy.deepcopy(order)
        changed["initialization_source"][field] = wrong
        with pytest.raises(ValueError):
            plan_import_initialization(profile, changed)


def test_registered_fixed_statistics_are_bound_to_the_validated_order(tmp_path):
    parameters, _, raw = normalized_source(tmp_path, batch_norm=True)
    data, probe = dataset(tmp_path, parameters)
    store = OnnxInitializationStore(tmp_path / "registry")
    registered = store.create(tmp_path / "normalized.onnx", hashlib.sha256(raw).hexdigest(),
        target=parameters, training_probe=probe, normalization_wrapper=True)
    assert registered["artifact"]["metadata"]["contract_id"] == NORMALIZED
    assert registered["normalization_sha256"] and registered["loss"] == "source_normalized_output_mse"
    assert OnnxInitializationStore(store.root).get(registered["artifact"]["artifact_id"]) == registered
    profile, order, _ = normalized_order(tmp_path, parameters)
    order["initialization_source"]["artifact"] = registered["artifact"]
    report = store.inspect_order(profile, order)
    assert report["service_registration"] == "verified" and not report["training_ready"]
    assert report["normalization_sha256"] == registered["normalization_sha256"]
    assert report["normalization"] == "fixed_source_constants"
    assert not list(store.root.glob(".pending-*"))
    assert (tmp_path / "normalized.onnx").read_bytes() == raw and (tmp_path / "data.npz").read_bytes() == data


@pytest.fixture(scope="module")
def normalized_artifact(tmp_path_factory):
    directory = tmp_path_factory.mktemp("normalized-execution-source")
    parameters, _, raw = normalized_source(directory, batch_norm=True)
    data, request = dataset(directory, parameters)
    package, manifest = build_initialization(raw, parameters, data, request, directory, normalization_wrapper=True)
    return package, manifest, parameters


def normalized_context(tmp_path, artifact):
    context = context_for(tmp_path, artifact)
    source = context.runtime.metadata["onnx_initialization_order"]["initialization_source"]
    source.update(contract=NORMALIZED, normalization="fixed_source_constants")
    source["artifact"]["metadata"] = {"contract_id": NORMALIZED}
    return context


def test_node_loads_exact_source_statistics_and_original_weights(tmp_path, normalized_artifact):
    context = normalized_context(tmp_path, normalized_artifact)
    model = build_cnn_model(context.parameters)
    stats, identity = initialize_model(context, model)
    assert [value.tolist() for value in stats] == [[2., -3.], [.5, 4.], [10., -20.], [2., .25]]
    assert mapped_state_digest(model.state_dict()) == normalized_artifact[1]["initial_state_sha256"]
    assert identity["normalization"] == "fixed_source_constants" and identity["optimizer"] == "new"
    assert identity["normalization_sha256"] == normalized_artifact[1]["normalization_sha256"]
    assert identity["loss"] == "source_normalized_output_mse"


@pytest.fixture(scope="module", params=[1, 2, 3])
def dimension_artifact(request, tmp_path_factory):
    directory = tmp_path_factory.mktemp("normalized-dimension-" + str(request.param))
    parameters, _, raw = normalized_source(directory, request.param, batch_norm=True)
    data, probe = dataset(directory, parameters)
    package, manifest = build_initialization(raw, parameters, data, probe, directory, normalization_wrapper=True)
    return package, manifest, parameters


@pytest.mark.parametrize("stop_epoch", [1, 2])
def test_fixed_statistics_training_and_recovery_match_continuous_result(tmp_path, dimension_artifact, monkeypatch, stop_epoch):
    baseline_root, trial_root = tmp_path / "baseline", tmp_path / "trial"
    baseline_root.mkdir()
    trial_root.mkdir()
    baseline_context = normalized_context(baseline_root, dimension_artifact)
    trial_context = normalized_context(trial_root, dimension_artifact)
    baseline = execute_cnn_field(baseline_context)
    expected = torch.load(baseline.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    completed = []
    def interrupt():
        completed.append(1)
        if len(completed) == stop_epoch:
            raise RuntimeError("stop normalized checkpoint")
    with pytest.raises(RuntimeError, match="stop normalized checkpoint"):
        execute_cnn_field(trial_context, _checkpoint_observer=interrupt)
    steps = []
    original_step = torch.optim.Adam.step
    def observe_step(self, *args, **kwargs):
        steps.append(1)
        return original_step(self, *args, **kwargs)
    monkeypatch.setattr(torch.optim.Adam, "step", observe_step)
    resumed = execute_cnn_field(trial_context)
    actual = torch.load(resumed.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    assert len(steps) == 2 - stop_epoch
    assert mapped_state_digest(actual["state_dict"]) == mapped_state_digest(expected["state_dict"])
    assert [actual[key].tolist() for key in ("input_mean", "input_scale", "output_mean", "output_scale")] == [
        [2., -3.], [.5, 4.], [10., -20.], [2., .25]]
    report = json.loads(Path(resumed.artifacts["report"]).read_bytes())
    assert report["training"]["initialization"]["normalization_sha256"] == dimension_artifact[1]["normalization_sha256"]
    assert report["training"]["initialization"]["loss"] == "source_normalized_output_mse"
    assert (trial_root / "initialization.zip").read_bytes() == dimension_artifact[0]
    assert (baseline_root / "initialization.zip").read_bytes() == dimension_artifact[0]


@pytest.mark.parametrize("fault", ["order", "package", "policy"])
def test_changed_initialization_never_falls_back_to_fresh_training(tmp_path, normalized_artifact, monkeypatch, fault):
    context = normalized_context(tmp_path, normalized_artifact)
    def interrupt():
        raise RuntimeError("stop normalized checkpoint")
    with pytest.raises(RuntimeError, match="stop normalized checkpoint"):
        execute_cnn_field(context, _checkpoint_observer=interrupt)
    order = context.runtime.metadata["onnx_initialization_order"]
    if fault == "order":
        order["order_id"] = "different-order"
    elif fault == "policy":
        order["initialization_source"]["normalization"] = "identity_preserve_source_semantics"
    else:
        (tmp_path / "initialization.zip").write_bytes(b"damaged source")
    def forbidden(*args, **kwargs):
        pytest.fail("changed initialization must not resume or start fresh updates")
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
    with pytest.raises(ValueError):
        execute_cnn_field(context)


@pytest.fixture(scope="module")
def normalized_registration(tmp_path_factory, request):
    directory = tmp_path_factory.mktemp("normalized-registered-source")
    parameters, _, raw = normalized_source(directory, getattr(request, "param", 2), batch_norm=True)
    _, probe = dataset(directory, parameters)
    store = OnnxInitializationStore(directory / "registry")
    registered = store.create(directory / "normalized.onnx", hashlib.sha256(raw).hexdigest(),
        target=parameters, training_probe=probe, normalization_wrapper=True)
    return store, registered


@pytest.mark.parametrize("window,completed", [("epoch1", 1), ("partial_publish", 2)])
@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_public_order_survives_real_node_exit_and_recovers_via_http(tmp_path, dimension, window, completed):
    from tests.service.test_onnx_import_hard_exit import _preserved_files, _runner
    from tests.service.test_onnx_normalized_api import production_body, registration_body

    body = registration_body(tmp_path, dimension)
    jobs = tmp_path / "jobs"
    marker = tmp_path / "owned-node-exit.json"
    app = create_app(jobs_dir=jobs, runner=_runner(marker, window))
    with TestClient(app) as client:
        response = client.post("/onnx-initializations", json=body)
        assert response.status_code == 201, response.text
        registered = response.json()
        order = production_body(tmp_path, registered, body, epochs=2)
        assert client.get("/jobs").json()["jobs"] == []
        accepted = client.post("/production-orders", json=order)
        assert accepted.status_code == 202, accepted.text
        root_id = accepted.json()["job_id"]
        failed = _wait(client, root_id)
        assert failed["status"] == "failed" and marker.exists(), failed
        source_files = _preserved_files(jobs / root_id)
        assert source_files
    app = create_app(jobs_dir=jobs)
    with TestClient(app) as client:
        preview = client.post("/jobs/" + root_id + "/retry/validate", json={"idempotency_key": "normalized-retry"})
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert "onnx_stopped_lineage" in preview.json()["checked"]
        accepted = client.post("/jobs/" + root_id + "/retry", json={"idempotency_key": "normalized-retry"})
        assert accepted.status_code == 202, accepted.text
        retry_id = accepted.json()["job_id"]
        restored = _wait(client, retry_id)
        assert restored["status"] == "succeeded", restored.get("error")
        assert restored["summary"]["resumed_from_epoch"] == completed
        assert restored["summary"]["resume_source_job_id"] == root_id
        events = client.get("/jobs/" + retry_id + "/events").json()
        assert [event["epoch"] for event in events if event["event"] == "epoch"] == list(range(completed + 1, 3))
        assert _preserved_files(jobs / root_id) == source_files
        replay = client.post("/jobs/" + root_id + "/retry", json={"idempotency_key": "normalized-retry"})
        assert replay.status_code == 202 and replay.json()["job_id"] == retry_id
        baseline_order = copy.deepcopy(order)
        baseline_order["order_id"] = "normalized-continuous"
        response = client.post("/production-orders", json=baseline_order)
        assert response.status_code == 202, response.text
        baseline = response.json()
        assert _wait(client, baseline["job_id"])["status"] == "succeeded"
        actual = torch.load(jobs / retry_id / "cnn/cnn_field.pt", map_location="cpu", weights_only=True)
        expected = torch.load(jobs / baseline["job_id"] / "cnn/cnn_field.pt", map_location="cpu", weights_only=True)
        assert mapped_state_digest(actual["state_dict"]) == mapped_state_digest(expected["state_dict"])
        assert [actual[key].tolist() for key in ("input_mean", "input_scale", "output_mean", "output_scale")] == [
            [2., -3.], [.5, 4.], [10., -20.], [2., .25]]
        card = client.get("/jobs/" + retry_id + "/card").json()
        assert card["training"]["initialization"]["normalization"] == "fixed_source_constants"
        assert card["training"]["initialization"]["normalization_sha256"] == registered["normalization_sha256"]
        assert card["training"]["initialization"]["loss"] == registered["loss"]
        assert client.get("/jobs/" + retry_id + "/model").status_code == 200


@pytest.mark.parametrize("fault", ["digest", "missing", "contract"])
def test_registry_cannot_substitute_fixed_statistics_identity(tmp_path, normalized_registration, fault):
    from tests.service.test_onnx_initialization_store import local_store

    store, registered = local_store(tmp_path, normalized_registration)
    profile, order, _ = normalized_order(tmp_path, registered["target"])
    order["initialization_source"]["artifact"] = registered["artifact"]
    directory = store.root / registered["artifact"]["artifact_id"]
    package_before = (directory / "initialization.zip").read_bytes()
    path = directory / "record.json"
    record = json.loads(path.read_bytes())
    if fault == "digest":
        record["normalization_sha256"] = "0" * 64
    elif fault == "missing":
        record.pop("normalization_sha256")
    else:
        record["contract"] = "onnx-cnn-initialization-v1"
        record.pop("normalization_sha256")
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError):
        store.inspect_order(profile, order)
    assert (directory / "initialization.zip").read_bytes() == package_before
