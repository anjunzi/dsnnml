"""CNN temporal storage contract, not numerical qualification or admission."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from tests.service.test_s3_publication_config import configuration, write_configuration


def cnn_configuration():
    return dict(configuration(), schema_version="s3-publication-service-v4",
                execution_shape="cnn_temporal_v1")


def test_cnn_output_configuration_selects_independent_shape_and_four_roles(tmp_path):
    from dsnnml.domain.component_registry import component_catalog
    from dsnnml.service.s3_publication_config import load_publication_config

    before = {item.component for item in component_catalog()}
    path, digest = write_configuration(tmp_path, cnn_configuration())
    original = path.read_bytes()
    config = load_publication_config(path, sha256=digest)
    assert config.component is None and config.execution_shape == "cnn_temporal_v1"
    assert config.contract_version == "v4"
    assert config.roles == ("model", "model_card", "inference_metadata", "manifest")
    assert config.delivery_format == "onnx" and path.read_bytes() == original
    assert {item.component for item in component_catalog()} == before
    assert "cnn_temporal_v1" not in before


def cnn_files(tmp_path):
    from dsnnml.service.s3_publication_config import load_publication_config

    path, digest = write_configuration(tmp_path, cnn_configuration())
    config = load_publication_config(path, sha256=digest)
    root = tmp_path / "cnn-run"
    root.mkdir()
    for name, payload in (("model.onnx", b"abc"), ("card.json", b"{}"), ("inference.json", b"1234")):
        (root / name).write_bytes(payload)
    return root, dict(config=config, source_root=root, source_run_id="cnn-run", order_id="cnn-order",
                      order_checksum="sha256:" + "a" * 64,
                      files={"model": "model.onnx", "model_card": "card.json", "inference_metadata": "inference.json"})


def test_cnn_intent_retains_original_metadata_and_independent_state_version(tmp_path):
    from dsnnml.service.s3_publication_intent import (
        freeze_publication_intent,
        load_publication_intent,
    )

    _, arguments = cnn_files(tmp_path)
    intent = freeze_publication_intent(**arguments)
    raw = json.loads(intent.payload)
    assert raw["schema_version"] == "s3-publication-intent-v4"
    assert raw["execution_shape"] == "cnn_temporal_v1" and "component" not in raw
    assert intent.state_contract == "s3-run-publication-v4"
    assert raw["total_source_bytes"] == 9 and raw["manifest_budget_bytes"] == 32768
    expected = {k: v for k, v in arguments.items() if k != "files"}
    assert load_publication_intent(intent.payload, checksum=intent.checksum, **expected) == intent


@pytest.mark.parametrize("fault", ["v1", "v2", "v3", "missing_shape", "unknown_shape", "fake_component", "ambiguous", "roles"])
def test_cnn_temporal_config_rejects_ambiguous_or_old_scope(tmp_path, fault):
    from dsnnml.service.s3_publication_config import (
        S3PublicationConfigurationError,
        load_publication_config,
    )

    raw = cnn_configuration()
    if fault in {"v1", "v2", "v3"}:
        raw["schema_version"] = "s3-publication-service-" + fault
    elif fault == "missing_shape":
        raw.pop("execution_shape")
    elif fault == "unknown_shape":
        raw["execution_shape"] = "same_grid_temporal_v1"
    elif fault == "fake_component":
        raw["component"] = raw.pop("execution_shape")
    elif fault == "ambiguous":
        raw["component"] = "LSTMBlackbox"
    else:
        raw["roles"] = ["checkpoint"]
    path, digest = write_configuration(tmp_path, raw)
    with pytest.raises(S3PublicationConfigurationError):
        load_publication_config(path, sha256=digest)


def test_cnn_temporal_config_cannot_mix_direct_component_and_composition(tmp_path):
    from dsnnml.service.s3_publication_config import S3PublicationConfigurationError

    _, args = cnn_files(tmp_path)
    with pytest.raises(S3PublicationConfigurationError):
        replace(args["config"], component="LSTMBlackbox")
    with pytest.raises(S3PublicationConfigurationError):
        replace(args["config"], execution_shape=None)


@pytest.mark.parametrize("failure_stage", ["metadata", "preparation", "repeated_metadata"])
def test_cnn_temporal_repository_recovery_preserves_original_four_role_delivery(tmp_path, failure_stage):
    from botocore.exceptions import ClientError

    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.s3_artifact_store import S3ArtifactStoreError, S3RemoteArtifactStore
    from dsnnml.service.s3_publication_handoff import REQUIRED_CONTRACT
    from dsnnml.service.s3_publication_intent import freeze_publication_intent
    from dsnnml.service.s3_publication_upload import publish
    from tests.service.test_s3_publication_service_cpu import MemoryS3

    source, args = cnn_files(tmp_path)
    config, repository = args["config"], ProductionOrderRepository(tmp_path)
    order = {"order_id": "cnn-order"}
    acceptance = dict(schema_version="2.0", criteria_version="v2", status="not_requested", publishable=False,
                      required_count=0, passed_count=0, criteria=[], optional_warning_count=0,
                      optional_warning_criteria=[], error=None)
    summary = dict(acceptance=acceptance, acceptance_status="not_requested")
    (source / "card.json").write_text(json.dumps(dict(acceptance=acceptance)), encoding="utf-8")
    initial = dict(job_id="cnn-run", order_id="cnn-order", status="pending")
    repository.reserve(order=order, job_id="cnn-run", request_fingerprint="synthetic-temporal-bytes",
                       idempotency_key=None, initial_run=initial)
    repository.upsert_run(dict(initial, status="running", summary=summary,
                               acceptance=acceptance, acceptance_status="not_requested"))
    args["order_checksum"] = "sha256:" + hashlib.sha256(json.dumps(
        order, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    intent = freeze_publication_intent(**args)
    if failure_stage == "preparation":
        repository.upsert_run(dict(repository.get_run("cnn-run"), s3_publication_required={
            "contract": REQUIRED_CONTRACT, "config_sha256": config.sha256}))
        with pytest.raises(RuntimeError, match="synthetic preparation"):
            with repository.publication_preparation(expected=repository.get_run_with_order("cnn-run"),
                                                    intent=intent, config=config):
                raise RuntimeError("synthetic preparation")
    else:
        repository.register_publication_intent(expected=repository.get_run_with_order("cnn-run"),
                                              intent=intent, config=config)
    original = {p.name: p.read_bytes() for p in source.iterdir()}

    class TemporalS3(MemoryS3):
        failures_left = 2 if failure_stage == "repeated_metadata" else int(failure_stage == "metadata")

        def put_object(self, **request):
            if request["Key"].endswith("inference_metadata.json") and self.failures_left:
                self.failures_left -= 1
                raise ClientError({"Error": {"Code": "AccessDenied"},
                                   "ResponseMetadata": {"HTTPStatusCode": 403}}, "PutObject")
            return super().put_object(**request)

    sdk = TemporalS3()
    sdk.fail_card_once = False
    with S3RemoteArtifactStore(config.profile, client=sdk) as store:
        if failure_stage != "preparation":
            with pytest.raises(S3ArtifactStoreError):
                publish(repository, expected=repository.get_run_with_order("cnn-run"), config=config, store=store)
        repository.settle_publication(expected=repository.get_run_with_order("cnn-run"), config=config, outcome="failed")
        failed = repository.get_run_with_order("cnn-run")
        remote_before = dict(sdk.objects)
        (source / "inference.json").write_bytes(b"1243")
        with pytest.raises(ValueError):
            repository.reserve_publication_retry(source=failed, job_id="corrupt-retry", config=config, store=store)
        assert repository.get_run("corrupt-retry") is None and sdk.objects == remote_before
        (source / "inference.json").write_bytes(original["inference.json"])
        pending, replayed = repository.reserve_publication_retry(source=failed, job_id="cnn-retry", config=config, store=store)
        assert not replayed
        queued = repository.get_run_with_order(pending["job_id"])
        (source / "inference.json").write_bytes(b"1243")
        with pytest.raises(ValueError):
            publish(repository, expected=queued, config=config, store=store)
        assert repository.get_run_with_order(pending["job_id"]) == queued and sdk.objects == remote_before
        (source / "inference.json").write_bytes(original["inference.json"])
        if failure_stage == "repeated_metadata":
            with pytest.raises(S3ArtifactStoreError):
                publish(repository, expected=queued, config=config, store=store)
            repository.settle_publication(expected=repository.get_run_with_order(pending["job_id"]),
                                          config=config, outcome="failed")
            second = repository.get_run_with_order(pending["job_id"])
            pending, _ = repository.reserve_publication_retry(source=second, job_id="cnn-third", config=config, store=store)
            assert [a["run_id"] for a in pending["s3_publication_retry"]["ancestors"]] == ["cnn-retry", "cnn-run"]
            assert pending["s3_publication"]["intent_json"] == intent.payload.decode("utf-8")
        publish(repository, expected=repository.get_run_with_order(pending["job_id"]), config=config, store=store)
        done, _ = repository.settle_publication(expected=repository.get_run_with_order(pending["job_id"]),
                                                config=config, store=store, outcome="succeeded")
    assert done["status"] == "succeeded" and done["summary"] == summary
    assert done["s3_publication"]["contract"] == "s3-run-publication-v4"
    assert set(done["s3_publication"]["receipts"]) == {"model", "model_card", "inference_metadata", "manifest"}
    assert repository.get_run_with_order("cnn-run") == failed
    if failure_stage == "repeated_metadata":
        assert repository.get_run_with_order("cnn-retry") == second
    assert {p.name: p.read_bytes() for p in source.iterdir()} == original
    assert not (tmp_path / "cnn-retry").exists()
    assert not (tmp_path / "cnn-third").exists()
    manifest = json.loads(next(data for key, data in sdk.objects.items() if key.endswith("/manifest.json")))
    assert manifest["schema_version"] == "s3-run-manifest-v4"
    assert manifest["execution_shape"] == "cnn_temporal_v1" and "component" not in manifest
    assert manifest["source_run_id"] == "cnn-run" and len(sdk.objects) == 4
    validate_schema("s3-run-manifest", manifest)
    validate_schema("s3-run-publication", done["s3_publication"])


def validate_schema(name, value):
    import jsonschema

    contracts = Path(__file__).resolve().parents[2] / "contracts"
    schema = json.loads((contracts / (name + "-v4.schema.json")).read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    validator.validate(value)
    for suffix in ("", "-v2", "-v3"):
        old = json.loads((contracts / (name + suffix + ".schema.json")).read_text(encoding="utf-8"))
        assert not jsonschema.Draft202012Validator(old).is_valid(value)
    if "execution_shape" in value:
        invalid = dict(value, component="LSTMBlackbox")
        assert not validator.is_valid(invalid)
    return validator


def test_cnn_temporal_configuration_schema_and_documented_example(tmp_path):
    from dsnnml.service.s3_publication_config import load_publication_config

    validator = validate_schema("s3-publication-service", cnn_configuration())
    contracts = Path(__file__).resolve().parents[2] / "contracts"
    raw = json.loads((contracts / "examples/s3-publication-cnn-temporal-service.json").read_text(encoding="utf-8"))
    validator.validate(raw)
    path, digest = write_configuration(tmp_path, raw)
    config = load_publication_config(path, sha256=digest)
    assert config.execution_shape == "cnn_temporal_v1" and config.component is None


@pytest.mark.parametrize("fault", ["missing_role", "extra_role", "missing_file", "object_budget", "total_budget"])
def test_cnn_temporal_freeze_rejects_incomplete_or_over_budget_delivery(tmp_path, fault):
    from dsnnml.service.s3_publication_intent import (
        S3PublicationIntentError,
        freeze_publication_intent,
    )

    root, args = cnn_files(tmp_path)
    if fault == "missing_role":
        args["files"].pop("inference_metadata")
    elif fault == "extra_role":
        args["files"]["checkpoint"] = "inference.json"
    elif fault == "missing_file":
        args["files"]["inference_metadata"] = "absent.json"
    else:
        limits = dict(max_object_bytes=3) if fault == "object_budget" else dict(
            max_object_bytes=32768, max_publication_bytes=32776)
        args["config"] = replace(args["config"], profile=replace(args["config"].profile, **limits))
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    with pytest.raises(S3PublicationIntentError):
        freeze_publication_intent(**args)
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before


@pytest.mark.parametrize("fault", ["version", "shape", "component", "metadata_size", "raised_budget", "field_config"])
def test_rehashed_cnn_temporal_intent_cannot_change_original_scope_or_budget(tmp_path, fault):
    from dsnnml.service.s3_publication_intent import (
        S3PublicationIntentError,
        freeze_publication_intent,
        load_publication_intent,
    )

    _, args = cnn_files(tmp_path)
    intent = freeze_publication_intent(**args)
    raw = json.loads(intent.payload)
    expected = {key: value for key, value in args.items() if key != "files"}
    if fault == "version":
        raw["schema_version"] = "s3-publication-intent-v2"
    elif fault == "shape":
        raw["execution_shape"] = "same_grid_temporal_v1"
    elif fault == "component":
        raw["component"] = "LSTMBlackbox"
    elif fault == "metadata_size":
        raw["objects"]["inference_metadata"]["size_bytes"] = True
    elif fault == "raised_budget":
        raw["manifest_budget_bytes"] += 1
    else:
        expected["config"] = replace(args["config"], component="FieldSurrogate", execution_shape=None)
    payload = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
    with pytest.raises(S3PublicationIntentError):
        load_publication_intent(payload, checksum="sha256:" + hashlib.sha256(payload).hexdigest(), **expected)


def test_loading_cnn_temporal_storage_contract_does_not_open_service_admission(tmp_path):
    from types import SimpleNamespace

    from dsnnml.service.runner import DefaultJobRunner
    from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
    from dsnnml.service.s3_publication_service import S3PublicationService
    from tests.service.test_cnn_temporal_graph import recipe
    from tests.service.test_s3_publication_service_cpu import MemoryS3

    _, args = cnn_files(tmp_path)
    root = Path(__file__).resolve().parents[2]
    request = json.loads((root / "sample_data/minimal_cnn_temporal/validation_request.json").read_text("utf-8"))
    order = dict(order_id="synthetic-cnn-order", initialization_policy="fresh", requested_delivery_format="onnx",
        recipe_snapshot=recipe("synthetic-cnn-source", "a" * 64, request["parameters"]),
        data_bindings={"cnn.training_data": request["artifact"]})
    source, queried = [None], []

    def lookup(job_id):
        queried.append(job_id)
        return source[0]

    manager = SimpleNamespace(_runner=DefaultJobRunner(), _orders=SimpleNamespace(get_run_with_order=lookup))
    sdk = MemoryS3()
    with S3RemoteArtifactStore(args["config"].profile, client=sdk) as store:
        service = S3PublicationService(args["config"], store)
        assert not service.matches(manager, SimpleNamespace(device="cpu"), order)
        assert queried == ["synthetic-cnn-source"]
        # Counterfactual selection only: no actual source, job, training or
        # publication authority is created by this repository double.
        source[0] = {"run": {"status": "succeeded"}, "order": {"recipe_snapshot": {
            "nodes": [{"component": "CNNFieldEncoder", "parameters": {}}]}}}
        assert service.matches(manager, SimpleNamespace(device="cpu"), order)
        assert queried == ["synthetic-cnn-source", "synthetic-cnn-source"]
    assert not sdk.objects and not sdk.puts

