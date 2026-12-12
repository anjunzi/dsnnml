"""Approved maintainer configuration and byte-pinned field delivery boundaries.

Synthetic files are NOT qualified numerical models. No training or S3 writes.
"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from tests.service.test_s3_publication_config import configuration, write_configuration


def field_configuration():
    return dict(configuration(), schema_version="s3-publication-service-v2", component="FieldSurrogate")


def test_field_output_requires_explicit_versioned_maintainer_configuration(tmp_path):
    from dsnnml.service.s3_publication_config import load_publication_config

    path, digest = write_configuration(tmp_path, field_configuration())
    before = path.read_bytes()
    config = load_publication_config(path, sha256=digest)
    assert config.component == "FieldSurrogate"
    assert config.roles == ("model", "model_card", "inference_metadata", "manifest")
    assert config.delivery_format == "onnx"
    assert path.read_bytes() == before
    path, digest = write_configuration(tmp_path, configuration())
    legacy = load_publication_config(path, sha256=digest)
    assert legacy.component == "LSTMBlackbox"
    assert legacy.roles == ("model", "model_card", "manifest")


def field_files(tmp_path):
    from dsnnml.service.s3_publication_config import load_publication_config

    path, digest = write_configuration(tmp_path, field_configuration())
    config = load_publication_config(path, sha256=digest)
    root = tmp_path / "field-run"
    root.mkdir()
    for name, payload in (("model.onnx", b"abc"), ("card.json", b"{}"), ("inference.json", b"1234")):
        (root / name).write_bytes(payload)
    return root, dict(config=config, source_root=root, source_run_id="field-run",
                      order_id="field-order", order_checksum="sha256:" + "a" * 64,
                      files={"model": "model.onnx", "model_card": "card.json", "inference_metadata": "inference.json"})


def test_field_intent_pins_metadata_as_original_bytes_and_rejects_changed_metadata(tmp_path):
    from dsnnml.service.s3_publication_intent import (
        S3PublicationIntentError,
        freeze_publication_intent,
        load_publication_intent,
    )

    root, args = field_files(tmp_path)
    intent = freeze_publication_intent(**args)
    record = json.loads(intent.payload)
    assert record["schema_version"] == "s3-publication-intent-v2"
    assert record["component"] == "FieldSurrogate"
    assert set(record["objects"]) == {"model", "model_card", "inference_metadata"}
    assert record["total_source_bytes"] == 9
    expected = {key: value for key, value in args.items() if key != "files"}
    assert load_publication_intent(intent.payload, checksum=intent.checksum, **expected) == intent
    (root / "inference.json").write_bytes(b"1243")
    with pytest.raises(S3PublicationIntentError):
        load_publication_intent(intent.payload, checksum=intent.checksum, **expected)
    assert (root / "model.onnx").read_bytes() == b"abc"
    assert (root / "card.json").read_bytes() == b"{}"
    assert (root / "inference.json").read_bytes() == b"1243"


@pytest.mark.parametrize("failure_stage", ["card_upload", "metadata_upload", "preparation"])
def test_field_publication_retry_keeps_original_metadata_and_four_fixed_receipts(tmp_path, failure_stage):
    from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
    from dsnnml.service.s3_artifact_store import S3ArtifactStoreError, S3RemoteArtifactStore
    from dsnnml.service.s3_publication_intent import freeze_publication_intent
    from dsnnml.service.s3_publication_upload import publish
    from tests.service.test_s3_publication_service_cpu import MemoryS3

    source, args = field_files(tmp_path)
    repository = ProductionOrderRepository(tmp_path)
    order = {"order_id": "field-order"}
    acceptance = dict(schema_version="2.0", criteria_version="v2", status="not_requested", publishable=False,
                      required_count=0, passed_count=0, criteria=[], optional_warning_count=0,
                      optional_warning_criteria=[], error=None)
    summary = dict(acceptance=acceptance, acceptance_status="not_requested")
    (source / "card.json").write_text(json.dumps(dict(acceptance=acceptance)), encoding="utf-8")
    initial = dict(job_id="field-run", order_id="field-order", status="pending")
    repository.reserve(order=order, job_id="field-run", request_fingerprint="synthetic-field",
                       idempotency_key=None, initial_run=initial)
    repository.upsert_run(dict(initial, status="running", summary=summary,
                               acceptance=acceptance, acceptance_status="not_requested"))
    args["order_checksum"] = "sha256:" + hashlib.sha256(json.dumps(
        order, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    config = args["config"]
    intent = freeze_publication_intent(**args)
    if failure_stage == "preparation":
        from dsnnml.service.s3_publication_handoff import REQUIRED_CONTRACT

        repository.upsert_run(dict(repository.get_run("field-run"), s3_publication_required={
            "contract": REQUIRED_CONTRACT, "config_sha256": config.sha256}))
        with pytest.raises(RuntimeError, match="synthetic before intent commit"):
            with repository.publication_preparation(expected=repository.get_run_with_order("field-run"),
                                                    intent=intent, config=config):
                raise RuntimeError("synthetic before intent commit")
    else:
        repository.register_publication_intent(expected=repository.get_run_with_order("field-run"),
                                              intent=intent, config=config)
    original_files = {p.name: p.read_bytes() for p in source.iterdir()}
    from botocore.exceptions import ClientError

    class FieldMemoryS3(MemoryS3):
        """One lost external SDK write, not an internal collaborator mock."""

        fail_metadata_once = failure_stage == "metadata_upload"

        def put_object(self, **request):
            if request["Key"].endswith("inference_metadata.json") and self.fail_metadata_once:
                self.fail_metadata_once = False
                raise ClientError({"Error": {"Code": "AccessDenied"},
                                   "ResponseMetadata": {"HTTPStatusCode": 403}}, "PutObject")
            return super().put_object(**request)

    sdk = FieldMemoryS3()
    sdk.fail_card_once = failure_stage == "card_upload"
    with S3RemoteArtifactStore(config.profile, client=sdk) as store:
        if failure_stage != "preparation":
            with pytest.raises(S3ArtifactStoreError):
                publish(repository, expected=repository.get_run_with_order("field-run"), config=config, store=store)
        else:
            sdk.fail_card_once = False
        repository.settle_publication(expected=repository.get_run_with_order("field-run"), config=config, outcome="failed")
        failed = repository.get_run_with_order("field-run")
        if failure_stage == "metadata_upload":
            assert set(failed["run"]["s3_publication"]["receipts"]) == {"model", "model_card"}
            remote_before = dict(sdk.objects)
            (source / "inference.json").write_bytes(b"1243")
            with pytest.raises(ValueError):
                repository.reserve_publication_retry(source=failed, job_id="corrupt-metadata-retry", config=config, store=store)
            assert repository.get_run("corrupt-metadata-retry") is None
            assert sdk.objects == remote_before
            (source / "inference.json").write_bytes(original_files["inference.json"])
        pending, replayed = repository.reserve_publication_retry(source=failed, job_id="field-retry",
                                                                config=config, store=store)
        assert not replayed
        # Registration is not enough: dispatch must recheck original metadata.
        if failure_stage == "metadata_upload":
            before_dispatch = repository.get_run_with_order(pending["job_id"])
            (source / "inference.json").write_bytes(b"1243")
            with pytest.raises((ValueError, OrderConflictError)):
                publish(repository, expected=before_dispatch, config=config, store=store)
            assert repository.get_run_with_order(pending["job_id"]) == before_dispatch
            assert sdk.objects == remote_before
            (source / "inference.json").write_bytes(original_files["inference.json"])
        publish(repository, expected=repository.get_run_with_order(pending["job_id"]), config=config, store=store)
        done, _ = repository.settle_publication(expected=repository.get_run_with_order(pending["job_id"]),
                                                config=config, store=store, outcome="succeeded")
    assert done["status"] == "succeeded"
    assert done["s3_publication"]["contract"] == "s3-run-publication-v2"
    assert set(done["s3_publication"]["receipts"]) == {"model", "model_card", "inference_metadata", "manifest"}
    assert done["summary"] == summary
    assert repository.get_run_with_order("field-run") == failed
    assert {p.name: p.read_bytes() for p in source.iterdir()} == original_files
    assert not (tmp_path / "field-retry").exists()
    manifest = json.loads(next(data for key, data in sdk.objects.items() if key.endswith("/manifest.json")))
    assert manifest["schema_version"] == "s3-run-manifest-v2"
    assert manifest["component"] == "FieldSurrogate"
    assert manifest["source_run_id"] == "field-run"
    assert set(manifest["objects"]) == {"model", "model_card", "inference_metadata"}
    assert len(sdk.objects) == 4
    import jsonschema

    contracts = Path(__file__).resolve().parents[2] / "contracts"
    for name, value in (("s3-run-manifest", manifest), ("s3-run-publication", done["s3_publication"])):
        schema = json.loads((contracts / (name + "-v2.schema.json")).read_text("utf-8"))
        jsonschema.Draft202012Validator.check_schema(schema)
        validator = jsonschema.Draft202012Validator(schema)
        validator.validate(value)
        damaged = json.loads(json.dumps(value))
        damaged["objects" if name == "s3-run-manifest" else "receipts"].pop("inference_metadata")
        assert not validator.is_valid(damaged)

        old_schema = json.loads((contracts / (name + ".schema.json")).read_text("utf-8"))
        assert not jsonschema.Draft202012Validator(old_schema).is_valid(value)


@pytest.mark.parametrize("fault", ["old_version", "missing_component", "unknown_component", "lstm_v2", "extra_roles"])
def test_field_configuration_cannot_expand_an_old_or_unknown_approved_scope(tmp_path, fault):
    from dsnnml.service.s3_publication_config import (
        S3PublicationConfigurationError,
        load_publication_config,
    )

    raw = field_configuration()
    if fault == "old_version":
        raw["schema_version"] = "s3-publication-service-v1"
    elif fault == "missing_component":
        raw.pop("component")
    elif fault in {"unknown_component", "lstm_v2"}:
        raw["component"] = "arbitrary-graph" if fault == "unknown_component" else "LSTMBlackbox"
    else:
        raw["roles"] = ["checkpoint"]
    path, digest = write_configuration(tmp_path, raw)
    with pytest.raises(S3PublicationConfigurationError):
        load_publication_config(path, sha256=digest)


@pytest.mark.parametrize("fault", ["missing_role", "missing_file", "extra_role", "wrong_extension",
                                   "object_budget", "total_budget", "old_configuration"])
def test_field_freeze_refuses_incomplete_or_over_budget_originals(tmp_path, fault):
    from dsnnml.service.s3_publication_intent import (
        S3PublicationIntentError,
        freeze_publication_intent,
    )

    root, args = field_files(tmp_path)
    if fault == "missing_role":
        args["files"].pop("inference_metadata")
    elif fault == "missing_file":
        args["files"]["inference_metadata"] = "absent.json"
    elif fault == "extra_role":
        args["files"]["checkpoint"] = "inference.json"
    elif fault == "wrong_extension":
        args["files"]["inference_metadata"] = "model.onnx"
    elif fault == "old_configuration":
        args["config"] = replace(args["config"], component="LSTMBlackbox")
    else:
        limits = dict(max_object_bytes=3) if fault == "object_budget" else dict(
            max_object_bytes=32768, max_publication_bytes=32776)
        args["config"] = replace(args["config"], profile=replace(args["config"].profile, **limits))
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    with pytest.raises(S3PublicationIntentError):
        freeze_publication_intent(**args)
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before


@pytest.mark.parametrize("fault", ["version", "component", "remove_metadata", "metadata_size", "config_component"])
def test_rehashed_field_intent_cannot_downgrade_or_rebind_original_scope(tmp_path, fault):
    from dsnnml.service.s3_publication_intent import (
        S3PublicationIntentError,
        freeze_publication_intent,
        load_publication_intent,
    )

    _, args = field_files(tmp_path)
    intent = freeze_publication_intent(**args)
    raw = json.loads(intent.payload)
    expected = {key: value for key, value in args.items() if key != "files"}
    if fault == "version":
        raw["schema_version"] = "s3-publication-intent-v1"
    elif fault == "component":
        raw["component"] = "GNNTopologyModel"
    elif fault == "remove_metadata":
        raw["objects"].pop("inference_metadata")
    elif fault == "metadata_size":
        raw["objects"]["inference_metadata"]["size_bytes"] = True
    else:
        expected["config"] = replace(args["config"], component="GNNTopologyModel")
    payload = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
    with pytest.raises(S3PublicationIntentError):
        load_publication_intent(payload, checksum="sha256:" + hashlib.sha256(payload).hexdigest(), **expected)


def test_new_configuration_and_intent_have_separate_schemas_without_relaxing_v1(tmp_path):
    import jsonschema

    from dsnnml.service.s3_publication_intent import freeze_publication_intent

    _, args = field_files(tmp_path)
    records = {"s3-publication-service": field_configuration(),
               "s3-publication-intent": json.loads(freeze_publication_intent(**args).payload)}
    root = Path(__file__).resolve().parents[2] / "contracts"
    for name, record in records.items():
        schema = json.loads((root / (name + "-v2.schema.json")).read_text("utf-8"))
        jsonschema.Draft202012Validator.check_schema(schema)
        validator = jsonschema.Draft202012Validator(schema)
        validator.validate(record)
        old = jsonschema.Draft202012Validator(json.loads((root / (name + ".schema.json")).read_text("utf-8")))
        assert not old.is_valid(record)
        assert not validator.is_valid(dict(record, schema_version="unknown"))
