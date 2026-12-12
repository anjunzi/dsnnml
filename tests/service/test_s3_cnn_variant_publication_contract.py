"""Independent VAR-02 output intent scope, not yet service admission."""

import hashlib
import json
from dataclasses import replace

import pytest

from dsnnml.service.s3_publication_config import load_publication_config
from dsnnml.service.s3_publication_intent import freeze_publication_intent, load_publication_intent
from tests.service.test_s3_publication_config import configuration, write_configuration


def variant_configuration():
    value = dict(configuration(), schema_version="s3-publication-service-v5",
                 execution_shape="cnn_temporal_v1", variant_scope="custom_cnn_preset_lstm")
    value["profile"].update(max_object_bytes=1024 * 1024, max_publication_bytes=2 * 1024 * 1024)
    return value


def variant_files(tmp_path):
    path, digest = write_configuration(tmp_path, variant_configuration())
    config = load_publication_config(path, sha256=digest)
    root = tmp_path / "original-run"
    root.mkdir()
    for name, content in (("model.onnx", b"abc"), ("card.json", b"{}"), ("metadata.json", b"1234")):
        (root / name).write_bytes(content)
    return root, dict(config=config, source_root=root, source_run_id="original-run", order_id="original-order",
                     order_checksum="sha256:" + "a" * 64,
                     files=dict(model="model.onnx", model_card="card.json", inference_metadata="metadata.json"))


def test_variant_configuration_and_intent_pin_new_scope_without_replacing_v4(tmp_path):
    _, arguments = variant_files(tmp_path)
    config = arguments["config"]
    assert config.contract_version == "v5" and config.component is None
    assert config.target_identity == {"execution_shape": "cnn_temporal_v1", "variant_scope": "custom_cnn_preset_lstm"}
    intent = freeze_publication_intent(**arguments)
    raw = json.loads(intent.payload)
    assert raw["schema_version"] == "s3-publication-intent-v5"
    assert raw["variant_scope"] == "custom_cnn_preset_lstm" and raw["total_source_bytes"] == 9
    assert intent.state_contract == "s3-run-publication-v5"
    expected = {key: value for key, value in arguments.items() if key != "files"}
    assert load_publication_intent(intent.payload, checksum=intent.checksum, **expected) == intent


@pytest.mark.parametrize("fault", ["v1", "v2", "v3", "v4", "missing", "null", "saved_lstm", "list", "shape", "component", "checkpoint"])
def test_variant_config_cannot_extend_old_or_unsupported_scopes(tmp_path, fault):
    from dsnnml.service.s3_publication_config import S3PublicationConfigurationError

    raw = variant_configuration()
    if fault.startswith("v"):
        raw["schema_version"] = "s3-publication-service-" + fault
    elif fault == "missing":
        del raw["variant_scope"]
    elif fault in {"null", "saved_lstm", "list"}:
        raw["variant_scope"] = {"null": None, "saved_lstm": "saved_lstm", "list": ["custom_cnn_preset_lstm"]}[fault]
    elif fault == "shape":
        raw["execution_shape"] = "same_grid_temporal_v1"
    elif fault == "component":
        raw["component"] = "CNNFieldEncoder"
    else:
        raw["roles"] = ["checkpoint"]
    path, digest = write_configuration(tmp_path, raw)
    before = path.read_bytes()
    with pytest.raises(S3PublicationConfigurationError):
        load_publication_config(path, sha256=digest)
    assert path.read_bytes() == before


@pytest.mark.parametrize("fault", ["downgrade", "scope", "missing_scope", "shape", "budget", "metadata_size", "old_config"])
def test_rehashed_variant_intent_cannot_change_scope_or_original_budget(tmp_path, fault):
    from dsnnml.service.s3_publication_intent import S3PublicationIntentError

    root, arguments = variant_files(tmp_path)
    intent = freeze_publication_intent(**arguments)
    value = json.loads(intent.payload)
    expected = {key: value for key, value in arguments.items() if key != "files"}
    if fault == "downgrade":
        value["schema_version"] = "s3-publication-intent-v4"
    elif fault == "scope":
        value["variant_scope"] = "saved_lstm"
    elif fault == "missing_scope":
        del value["variant_scope"]
    elif fault == "shape":
        value["execution_shape"] = "same_grid_temporal_v1"
    elif fault == "budget":
        value["manifest_budget_bytes"] += 1
    elif fault == "metadata_size":
        value["objects"]["inference_metadata"]["size_bytes"] = True
    else:
        expected["config"] = replace(arguments["config"], variant_scope=None)
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    with pytest.raises(S3PublicationIntentError):
        load_publication_intent(raw, checksum="sha256:" + hashlib.sha256(raw).hexdigest(), **expected)
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before


def test_variant_config_load_is_not_service_admission(tmp_path):
    from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
    from dsnnml.service.s3_publication_service import S3PublicationService
    from tests.service.test_s3_publication_service_cpu import MemoryS3

    _, arguments = variant_files(tmp_path)
    config = arguments["config"]
    sdk = MemoryS3()
    with S3RemoteArtifactStore(config.profile, client=sdk) as store:
        service = S3PublicationService(config, store)
        assert not service.matches(None, None, {})
    assert not sdk.puts and not sdk.objects


@pytest.mark.parametrize("failure_stage", ["preparation", "metadata", "repeated_metadata"])
def test_variant_repository_preserves_scope_budget_and_ancestors_across_failure(
        tmp_path, failure_stage, *, files_factory=variant_files, version="v5", scope="custom_cnn_preset_lstm"):
    from botocore.exceptions import ClientError

    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.s3_artifact_store import S3ArtifactStoreError, S3RemoteArtifactStore
    from dsnnml.service.s3_publication_handoff import REQUIRED_CONTRACT
    from dsnnml.service.s3_publication_upload import publish
    from tests.service.test_s3_publication_service_cpu import MemoryS3

    source, args = files_factory(tmp_path)
    config, repository = args["config"], ProductionOrderRepository(tmp_path)
    order = {"order_id": "original-order"}
    acceptance = dict(schema_version="2.0", criteria_version="v2", status="not_requested", publishable=False,
        required_count=0, passed_count=0, criteria=[], optional_warning_count=0, optional_warning_criteria=[], error=None)
    summary = dict(acceptance=acceptance, acceptance_status="not_requested")
    (source / "card.json").write_text(json.dumps(dict(acceptance=acceptance)), encoding="utf-8")
    initial = dict(job_id=source.name, order_id=order["order_id"], status="pending")
    repository.reserve(order=order, job_id=source.name, request_fingerprint="synthetic-" + version + "-bytes",
        idempotency_key=None, initial_run=initial)
    repository.upsert_run(dict(initial, status="running", summary=summary,
        acceptance=acceptance, acceptance_status="not_requested"))
    args["order_checksum"] = "sha256:" + hashlib.sha256(json.dumps(order, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    intent = freeze_publication_intent(**args)
    if failure_stage == "preparation":
        repository.upsert_run(dict(repository.get_run(source.name),
            s3_publication_required={"contract": REQUIRED_CONTRACT, "config_sha256": config.sha256}))
        with pytest.raises(RuntimeError, match="synthetic publication preparation"):
            with repository.publication_preparation(expected=repository.get_run_with_order(source.name), intent=intent, config=config):
                raise RuntimeError("synthetic publication preparation")
    else:
        repository.register_publication_intent(expected=repository.get_run_with_order(source.name), intent=intent, config=config)
    original = {p.name: p.read_bytes() for p in source.iterdir()}

    class VariantS3(MemoryS3):
        failures_left = 2 if failure_stage == "repeated_metadata" else int(failure_stage == "metadata")

        def put_object(self, **request):
            if request["Key"].endswith("inference_metadata.json") and self.failures_left:
                self.failures_left -= 1
                raise ClientError({"Error": {"Code": "AccessDenied"}, "ResponseMetadata": {"HTTPStatusCode": 403}}, "PutObject")
            return super().put_object(**request)

    sdk = VariantS3()
    sdk.fail_card_once = False
    with S3RemoteArtifactStore(config.profile, client=sdk) as store:
        if failure_stage != "preparation":
            with pytest.raises(S3ArtifactStoreError):
                publish(repository, expected=repository.get_run_with_order(source.name), config=config, store=store)
        repository.settle_publication(expected=repository.get_run_with_order(source.name), config=config, outcome="failed")
        failed = repository.get_run_with_order(source.name)
        partial = dict(sdk.objects)
        changed = replace(config, profile=replace(config.profile, max_publication_bytes=config.profile.max_publication_bytes + 1))
        with S3RemoteArtifactStore(changed.profile, client=sdk) as changed_store:
            with pytest.raises(ValueError):
                repository.reserve_publication_retry(source=failed, job_id="budget-reset", config=changed, store=changed_store)
        assert repository.get_run("budget-reset") is None and sdk.objects == partial
        (source / "metadata.json").write_bytes(b"1243")
        with pytest.raises(ValueError):
            repository.reserve_publication_retry(source=failed, job_id="tampered-source", config=config, store=store)
        assert repository.get_run("tampered-source") is None and sdk.objects == partial
        (source / "metadata.json").write_bytes(original["metadata.json"])
        pending, replayed = repository.reserve_publication_retry(source=failed, job_id="variant-second", config=config, store=store)
        assert not replayed
        if failure_stage == "repeated_metadata":
            with pytest.raises(S3ArtifactStoreError):
                publish(repository, expected=repository.get_run_with_order(pending["job_id"]), config=config, store=store)
            repository.settle_publication(expected=repository.get_run_with_order(pending["job_id"]), config=config, outcome="failed")
            second = repository.get_run_with_order(pending["job_id"])
            pending, _ = repository.reserve_publication_retry(source=second, job_id="variant-third", config=config, store=store)
            assert [a["run_id"] for a in pending["s3_publication_retry"]["ancestors"]] == ["variant-second", "original-run"]
        publish(repository, expected=repository.get_run_with_order(pending["job_id"]), config=config, store=store)
        done, _ = repository.settle_publication(expected=repository.get_run_with_order(pending["job_id"]),
            config=config, store=store, outcome="succeeded")
    assert done["status"] == "succeeded" and done["summary"] == summary
    assert done["s3_publication"]["contract"] == "s3-run-publication-" + version
    assert done["s3_publication"]["intent_json"] == intent.payload.decode()
    assert repository.get_run_with_order(source.name) == failed
    if failure_stage == "repeated_metadata":
        assert repository.get_run_with_order("variant-second") == second
    assert {p.name: p.read_bytes() for p in source.iterdir()} == original
    assert not (tmp_path / "variant-second").exists() and not (tmp_path / "variant-third").exists()
    manifest = json.loads(next(data for key, data in sdk.objects.items() if key.endswith("/manifest.json")))
    assert manifest["schema_version"] == "s3-run-manifest-" + version
    assert manifest["variant_scope"] == scope and len(sdk.objects) == 4
    validate_schema("s3-run-manifest", manifest, version=version)
    validate_schema("s3-run-publication", done["s3_publication"], version=version)


def validate_schema(name, value, *, version="v5"):
    from pathlib import Path

    import jsonschema

    root = Path(__file__).resolve().parents[2] / "contracts"
    schema = json.loads((root / (name + "-" + version + ".schema.json")).read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(schema).validate(value)
    old = json.loads((root / (name + "-v4.schema.json")).read_text(encoding="utf-8"))
    assert not jsonschema.Draft202012Validator(old).is_valid(value)
    if version == "v6":
        previous = json.loads((root / (name + "-v5.schema.json")).read_text(encoding="utf-8"))
        assert not jsonschema.Draft202012Validator(previous).is_valid(value)


def test_variant_config_and_intent_match_standalone_schemas(tmp_path):
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "contracts"
    raw = json.loads((root / "examples/s3-publication-cnn-variant-service.json").read_text(encoding="utf-8"))
    path, digest = write_configuration(tmp_path, raw)
    assert load_publication_config(path, sha256=digest).variant_scope == "custom_cnn_preset_lstm"
    validate_schema("s3-publication-service", raw)
    _, args = variant_files(tmp_path)
    validate_schema("s3-publication-intent", json.loads(freeze_publication_intent(**args).payload))
