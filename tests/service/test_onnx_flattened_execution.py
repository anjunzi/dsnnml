"""Flat source identity through registration, public orders and native CNN."""

import copy
import hashlib
import json
import os
from pathlib import Path

import onnx  # noqa: F401 -- native import order on Windows
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.onnx_initialization import plan_import_initialization
from dsnnml.models.cnn_designed import build_cnn_model
from dsnnml.service.app import create_app
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.cnn_onnx_initialization import initialize_model
from dsnnml.service.onnx_initialization_store import OnnxInitializationStore
from dsnnml.training.onnx_cnn_mapping import _digest, mapped_state_digest
from dsnnml.training.onnx_import import OnnxImportError
from dsnnml.training.onnx_initialization import build_initialization
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_onnx_initialization import context_for
from tests.service.test_onnx_initialization_preview import setup_order
from tests.training.test_onnx_cnn_flattened import flattened_source
from tests.training.test_onnx_cnn_mapping import target
from tests.training.test_onnx_training_probe import dataset

FLAT = "onnx-cnn-flat-normalized-initialization-v1"


def flat_order(tmp_path, parameters, package=b"not-a-verified-package"):
    profile, order, path = setup_order(tmp_path, (package, {}, parameters))
    source = order["initialization_source"]
    source.update(contract=FLAT, normalization="fixed_source_constants")
    source["artifact"]["metadata"] = {"contract_id": FLAT}
    return profile, order, path


def test_flat_order_has_distinct_identity_and_requires_fixed_statistics(tmp_path):
    profile, order, _ = flat_order(tmp_path, target())
    before = copy.deepcopy(order)
    plan = plan_import_initialization(profile, order)
    assert order == before and not plan["training_ready"]
    assert plan["contract"] == "onnx-order-flat-normalized-initialization-v1"
    changed = copy.deepcopy(order)
    changed["order_id"] = "other-flat-order"
    assert plan_import_initialization(profile, changed)["initialization_sha256"] != plan["initialization_sha256"]
    for field, value in (("normalization", "identity_preserve_source_semantics"),
                         ("contract", "onnx-cnn-normalized-initialization-v1")):
        changed = copy.deepcopy(order)
        changed["initialization_source"][field] = value
        with pytest.raises(ValueError):
            plan_import_initialization(profile, changed)


def test_flat_registration_is_revalidated_against_layout_and_order(tmp_path):
    parameters, _, raw = flattened_source(tmp_path, batch_norm=True)
    data, request = dataset(tmp_path, parameters)
    store = OnnxInitializationStore(tmp_path / "registry")
    registered = store.create(tmp_path / "flattened.onnx", hashlib.sha256(raw).hexdigest(), target=parameters,
        training_probe=request, normalization_wrapper=True, flattened_input=True)
    assert registered["artifact"]["metadata"]["contract_id"] == FLAT
    assert registered["input_layout"]["policy"] == "flat_channel_first_c_order"
    assert registered["input_layout"]["grid_shape"] == [2, 4, 4]
    assert registered["normalization"] == "fixed_source_constants"
    assert registered["loss"] == "source_normalized_output_mse"
    assert OnnxInitializationStore(store.root).get(registered["artifact"]["artifact_id"]) == registered
    profile, order, _ = flat_order(tmp_path, parameters)
    order["initialization_source"]["artifact"] = registered["artifact"]
    report = store.inspect_order(profile, order)
    assert report["service_registration"] == "verified" and not report["training_ready"]
    assert report["input_layout_sha256"] == registered["input_layout_sha256"]
    assert report["input_layout"] == registered["input_layout"]
    assert report["normalization_sha256"] == registered["normalization_sha256"]
    assert not list(store.root.glob(".pending-*"))
    assert (tmp_path / "flattened.onnx").read_bytes() == raw and (tmp_path / "data.npz").read_bytes() == data


@pytest.fixture(scope="module")
def flat_artifact(tmp_path_factory):
    directory = tmp_path_factory.mktemp("flat-execution-source")
    parameters, _, raw = flattened_source(directory, batch_norm=True)
    data, request = dataset(directory, parameters)
    package, manifest = build_initialization(raw, parameters, data, request, directory,
        normalization_wrapper=True, flattened_input=True)
    return package, manifest, parameters


def flat_context(tmp_path, artifact):
    context = context_for(tmp_path, artifact)
    source = context.runtime.metadata["onnx_initialization_order"]["initialization_source"]
    source.update(contract=FLAT, normalization="fixed_source_constants")
    source["artifact"]["metadata"] = {"contract_id": FLAT}
    return context


def test_node_binds_exact_original_state_statistics_and_layout(tmp_path, flat_artifact):
    context = flat_context(tmp_path, flat_artifact)
    model = build_cnn_model(context.parameters)
    stats, identity = initialize_model(context, model)
    assert [value.tolist() for value in stats] == [[2., -3.], [.5, 4.], [10., -20.], [2., .25]]
    assert mapped_state_digest(model.state_dict()) == flat_artifact[1]["initial_state_sha256"]
    assert identity["input_layout_sha256"] == flat_artifact[1]["input_layout_sha256"]
    assert identity["input_layout"] == flat_artifact[1]["input_layout"]
    assert identity["normalization_sha256"] == flat_artifact[1]["normalization_sha256"]
    assert identity["loss"] == "source_normalized_output_mse" and identity["optimizer"] == "new"


@pytest.fixture(scope="module", params=[1, 2, 3])
def dimension_artifact(request, tmp_path_factory):
    directory = tmp_path_factory.mktemp("flat-dimension-" + str(request.param))
    parameters, _, raw = flattened_source(directory, request.param, batch_norm=True)
    data, probe = dataset(directory, parameters)
    package, manifest = build_initialization(raw, parameters, data, probe, directory,
        normalization_wrapper=True, flattened_input=True)
    return package, manifest, parameters


@pytest.mark.parametrize("stop_epoch", [1, 2])
def test_flat_native_resume_preserves_layout_statistics_and_continuous_weights(tmp_path, dimension_artifact, stop_epoch):
    baseline_root, trial_root = tmp_path / "baseline", tmp_path / "trial"
    baseline_root.mkdir()
    trial_root.mkdir()
    baseline = execute_cnn_field(flat_context(baseline_root, dimension_artifact))
    expected = torch.load(baseline.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    trial = flat_context(trial_root, dimension_artifact)
    completed = []

    def stop():
        completed.append(1)
        if len(completed) == stop_epoch:
            raise RuntimeError("stop flat checkpoint")

    with pytest.raises(RuntimeError, match="stop flat checkpoint"):
        execute_cnn_field(trial, _checkpoint_observer=stop)
    # Recovery saves its adopted checkpoint once before any new epoch. Count
    # actual emitted epochs, not checkpoint callbacks (which include adoption).
    event_path = trial.runtime.local_workspace() / "events.jsonl"
    prior_events = len(event_path.read_text(encoding="utf-8").splitlines())
    resumed = execute_cnn_field(trial)
    events = [json.loads(line) for line in event_path.read_text(encoding="utf-8").splitlines()[prior_events:]]
    assert [event["epoch"] for event in events if event["event"] == "epoch"] == list(range(stop_epoch + 1, 3))
    assert next(event for event in events if event["event"] == "run_start")["resumed_from_epoch"] == stop_epoch
    actual = torch.load(resumed.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    assert mapped_state_digest(actual["state_dict"]) == mapped_state_digest(expected["state_dict"])
    assert [actual[key].tolist() for key in ("input_mean", "input_scale", "output_mean", "output_scale")] == [
        [2., -3.], [.5, 4.], [10., -20.], [2., .25]]
    card = json.loads(Path(resumed.artifacts["report"]).read_bytes())
    identity = card["training"]["initialization"]
    assert identity["input_layout_sha256"] == dimension_artifact[1]["input_layout_sha256"]
    assert identity["normalization_sha256"] == dimension_artifact[1]["normalization_sha256"]
    assert identity["loss"] == "source_normalized_output_mse"
    assert (trial_root / "initialization.zip").read_bytes() == dimension_artifact[0]


@pytest.fixture(scope="module")
def flat_registration(tmp_path_factory, request):
    dimension = getattr(request, "param", 2)
    directory = tmp_path_factory.mktemp("flat-registration-" + str(dimension))
    parameters, _, raw = flattened_source(directory, dimension, batch_norm=True)
    _, request = dataset(directory, parameters)
    jobs = directory / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/onnx-initializations", json={
            "source_path": str(directory / "flattened.onnx"), "source_sha256": hashlib.sha256(raw).hexdigest(),
            "target": parameters, "training_probe": request, "run_training_probe": True,
            "normalization": "fixed_source_constants", "source_input_layout": "flat_channel_first_c_order"})
        assert response.status_code == 201, response.text
        registered = response.json()
        assert client.get("/jobs").json()["jobs"] == []
    store = OnnxInitializationStore(jobs / ".onnx-initializations")
    return store, registered


@pytest.mark.parametrize("fault", ["missing_layout", "missing_digest", "digest", "layout_rehashed", "type_rehashed",
                                  "statistics", "contract", "target", "package"])
def test_flat_registry_cannot_substitute_source_or_layout(tmp_path, flat_registration, fault):
    from tests.service.test_onnx_initialization_store import local_store

    store, registered = local_store(tmp_path, flat_registration)
    profile, order, _ = flat_order(tmp_path, registered["target"])
    order["initialization_source"]["artifact"] = registered["artifact"]
    directory = store.root / registered["artifact"]["artifact_id"]
    path = directory / "record.json"
    record = json.loads(path.read_bytes())
    package = (directory / "initialization.zip").read_bytes()
    if fault.startswith("missing_"):
        record.pop("input_layout" if fault == "missing_layout" else "input_layout_sha256")
    elif fault == "digest":
        record["input_layout_sha256"] = "0" * 64
    elif fault.endswith("rehashed"):
        record["input_layout"]["grid_shape"] = [2., 4., 4.] if fault == "type_rehashed" else [2, 2, 8]
        record["input_layout_sha256"] = _digest(record["input_layout"])
    elif fault == "statistics":
        record["normalization_sha256"] = "0" * 64
    elif fault == "contract":
        record["contract"] = "onnx-cnn-normalized-initialization-v1"
    elif fault == "target":
        record["target"]["output_variables"].reverse()
        record["target_sha256"] = _digest(record["target"])
    else:
        (directory / "initialization.zip").write_bytes(b"changed fixture")
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises((ValueError, OnnxImportError)):
        store.inspect_order(profile, order)
    if fault != "package":
        assert (directory / "initialization.zip").read_bytes() == package


@pytest.mark.parametrize("fault", ["nonobject", "typed_grid", "source_rehashed", "digest"])
def test_flat_order_rejects_changed_worker_layout(tmp_path, flat_registration, monkeypatch, fault):
    from dsnnml.service import onnx_initialization_preview
    from tests.service.test_onnx_initialization_store import local_store

    store, registered = local_store(tmp_path, flat_registration)
    profile, order, _ = flat_order(tmp_path, registered["target"])
    order["initialization_source"]["artifact"] = registered["artifact"]
    actual_run = onnx_initialization_preview.subprocess.run

    def change_report(command, *args, **kwargs):
        result = actual_run(command, *args, **kwargs)
        path = Path(command[3]) / "report.json"
        report = json.loads(path.read_bytes())
        if fault == "nonobject":
            report["input_layout"] = []
        elif fault == "typed_grid":
            report["input_layout"]["grid_shape"] = [2., 4., 4.]
        elif fault == "source_rehashed":
            report["input_layout"]["shape_source"] = "unrelated-source"
        report["input_layout_sha256"] = "0" * 64 if fault == "digest" else _digest(report["input_layout"])
        path.write_text(json.dumps(report), encoding="utf-8")
        return result

    monkeypatch.setattr(onnx_initialization_preview.subprocess, "run", change_report)
    with pytest.raises((ValueError, OnnxImportError)):
        store.inspect_order(profile, order)


@pytest.mark.parametrize("fault", ["order", "contract", "package"])
def test_changed_flat_initialization_does_not_restart_training(tmp_path, flat_artifact, fault):
    context = flat_context(tmp_path, flat_artifact)

    def stop():
        raise RuntimeError("stop flat checkpoint")

    with pytest.raises(RuntimeError, match="stop flat checkpoint"):
        execute_cnn_field(context, _checkpoint_observer=stop)
    event_path = context.runtime.local_workspace() / "events.jsonl"
    before = event_path.read_bytes()
    order = context.runtime.metadata["onnx_initialization_order"]
    if fault == "order":
        order["order_id"] = "different-flat-order"
    elif fault == "contract":
        order["initialization_source"]["contract"] = "onnx-cnn-normalized-initialization-v1"
    else:
        (tmp_path / "initialization.zip").write_bytes(b"changed fixture")
    with pytest.raises(ValueError):
        execute_cnn_field(context)
    # Failure precedes any resumed run/epoch logging; no silent fresh restart.
    assert event_path.read_bytes() == before


@pytest.mark.parametrize("window,completed", [("epoch1", 1), ("partial_publish", 2)])
@pytest.mark.parametrize("flat_registration", [1, 2, 3], indirect=True)
def test_public_flat_run_recovers_real_node_exit_via_http(tmp_path, flat_registration, window, completed, request):
    from tests.service.test_onnx_import_hard_exit import _preserved_files, _runner
    from tests.service.test_onnx_import_order import order_for

    jobs, order = order_for(tmp_path, flat_registration)
    dimension = request.node.callspec.params["flat_registration"]
    assert flat_registration[1]["target"]["component_definition"]["architecture"]["spatial_dimension"] == dimension
    assert len(flat_registration[1]["input_layout"]["grid_shape"]) == dimension + 1
    order["initialization_source"].update(contract=FLAT, normalization="fixed_source_constants")
    marker = tmp_path / "owned-node-exit.json"
    app = create_app(jobs_dir=jobs, runner=_runner(marker, window))
    with TestClient(app) as client:
        assert client.get("/jobs").json()["jobs"] == []
        accepted = client.post("/production-orders", json=order)
        assert accepted.status_code == 202, accepted.text
        source = accepted.json()["job_id"]
        failed = _wait(client, source)
        assert failed["status"] == "failed" and "exitcode=73" in str(failed) and marker.exists(), failed
        evidence = json.loads(marker.read_bytes())
        assert evidence["run_id"] == source and evidence["window"] == window
        assert type(evidence["pid"]) is int and evidence["pid"] > 0 and evidence["pid"] != os.getpid()
        source_files = _preserved_files(jobs / source)
        assert any(name.endswith("-resume.json") for name in source_files)
        assert ("cnn/cnn_field.pt" in source_files) == (window == "partial_publish")
    app = create_app(jobs_dir=jobs)
    with TestClient(app) as client:
        from dsnnml.service.onnx_process_authority import FIELD
        from dsnnml.service.order_repository import ProductionOrderRepository

        repository = ProductionOrderRepository(jobs)
        saved_run = repository.get_run_with_order(source)["run"]
        unproven = copy.deepcopy(saved_run)
        unproven.pop(FIELD)
        # Remove only this fixture's real authority; never manufacture a stop.
        try:
            with repository._connect() as connection:
                connection.execute("UPDATE training_runs SET status_json = ? WHERE job_id = ?",
                                   (json.dumps(unproven), source))
            denied = client.post("/jobs/" + source + "/retry/validate", json={})
            assert denied.status_code == 200 and not denied.json()["eligible"]
            assert denied.json()["issues"][0]["code"] == "ONNX_RECOVERY_NOT_READY"
            rejected = client.post("/jobs/" + source + "/retry", json={"idempotency_key": "unproven-flat"})
            assert rejected.status_code == 409 and "ONNX_RECOVERY_NOT_READY" in rejected.text
            assert _preserved_files(jobs / source) == source_files
        finally:
            with repository._connect() as connection:
                connection.execute("UPDATE training_runs SET status_json = ? WHERE job_id = ?",
                                   (json.dumps(saved_run), source))
        preview = client.post("/jobs/" + source + "/retry/validate", json={})
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert "onnx_stopped_lineage" in preview.json()["checked"]
        response = client.post("/jobs/" + source + "/retry", json={"idempotency_key": "flat-retry"})
        assert response.status_code == 202, response.text
        retry = response.json()["job_id"]
        restored = _wait(client, retry)
        assert restored["status"] == "succeeded", restored.get("error")
        assert restored["summary"]["resumed_from_epoch"] == completed
        assert restored["summary"]["resume_source_job_id"] == source
        stages = client.get("/jobs/" + retry + "/stages").json()
        assert stages[0]["execution_runtime"]["executor"] == "node_process"
        events = client.get("/jobs/" + retry + "/events").json()
        assert [event["epoch"] for event in events if event["event"] == "epoch"] == list(range(completed + 1, 3))
        assert _preserved_files(jobs / source) == source_files
        replay = client.post("/jobs/" + source + "/retry", json={"idempotency_key": "flat-retry"})
        assert replay.status_code == 202 and replay.json()["job_id"] == retry
        baseline_order = copy.deepcopy(order)
        baseline_order["order_id"] = "flat-continuous"
        accepted = client.post("/production-orders", json=baseline_order)
        assert accepted.status_code == 202, accepted.text
        baseline = accepted.json()
        assert _wait(client, baseline["job_id"])["status"] == "succeeded"
        actual = torch.load(jobs / retry / "cnn/cnn_field.pt", map_location="cpu", weights_only=True)
        expected = torch.load(jobs / baseline["job_id"] / "cnn/cnn_field.pt", map_location="cpu", weights_only=True)
        assert mapped_state_digest(actual["state_dict"]) == mapped_state_digest(expected["state_dict"])
        card = client.get("/jobs/" + retry + "/card").json()
        identity = card["training"]["initialization"]
        assert identity["input_layout_sha256"] == flat_registration[1]["input_layout_sha256"]
        assert identity["normalization_sha256"] == flat_registration[1]["normalization_sha256"]
        assert client.get("/jobs/" + retry + "/model").status_code == 200
