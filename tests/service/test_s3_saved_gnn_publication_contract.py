"""VAR-04 independent storage scope, not model or remote admission."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from dsnnml.service.s3_publication_config import load_publication_config
from dsnnml.service.s3_publication_intent import freeze_publication_intent, load_publication_intent
from tests.service.test_s3_publication_config import configuration, write_configuration


def saved_gnn_configuration():
    value = dict(configuration(), schema_version="s3-publication-service-v7",
                 component="GNNTopologyModel", variant_scope="graph_saved_gnn")
    value["profile"].update(max_object_bytes=1024 * 1024, max_publication_bytes=2 * 1024 * 1024)
    return value


def saved_gnn_files(tmp_path):
    path, digest = write_configuration(tmp_path, saved_gnn_configuration())
    config = load_publication_config(path, sha256=digest)
    root = tmp_path / "original-run"
    root.mkdir()
    for name, content in (("model.onnx", b"abc"), ("card.json", b"{}"), ("metadata.json", b"1234")):
        (root / name).write_bytes(content)
    return root, dict(config=config, source_root=root, source_run_id="original-run", order_id="original-order",
                     order_checksum="sha256:" + "a" * 64,
                     files=dict(model="model.onnx", model_card="card.json", inference_metadata="metadata.json"))


def test_saved_gnn_has_independent_config_intent_and_receipt_versions(tmp_path):
    _, args = saved_gnn_files(tmp_path)
    config = args["config"]
    assert config.contract_version == "v7" and config.execution_shape is None
    assert config.target_identity == {"component": "GNNTopologyModel", "variant_scope": "graph_saved_gnn"}
    assert config.roles == ("model", "model_card", "inference_metadata", "manifest")
    intent = freeze_publication_intent(**args)
    record = json.loads(intent.payload)
    assert record["schema_version"] == "s3-publication-intent-v7"
    assert record["component"] == "GNNTopologyModel" and record["variant_scope"] == "graph_saved_gnn"
    assert record["total_source_bytes"] == 9 and "execution_shape" not in record
    assert intent.state_contract == "s3-run-publication-v7"
    expected = {k: v for k, v in args.items() if k != "files"}
    assert load_publication_intent(intent.payload, checksum=intent.checksum, **expected) == intent


@pytest.mark.parametrize("failure_stage", ["preparation", "metadata", "repeated_metadata"])
def test_saved_gnn_repository_keeps_original_budget_and_ancestors(tmp_path, failure_stage):
    from tests.service.test_s3_cnn_variant_publication_contract import (
        test_variant_repository_preserves_scope_budget_and_ancestors_across_failure as verify,
    )

    verify(tmp_path, failure_stage, files_factory=saved_gnn_files, version="v7", scope="graph_saved_gnn")


@pytest.mark.parametrize("fault", ["v1", "v2", "v3", "v4", "v5", "v6", "missing", "null", "cnn", "derived_pod", "list", "shape", "component", "checkpoint"])
def test_saved_gnn_config_rejects_downgrade_and_other_targets(tmp_path, fault):
    from dsnnml.service.s3_publication_config import S3PublicationConfigurationError

    raw = saved_gnn_configuration()
    if fault.startswith("v"):
        raw["schema_version"] = "s3-publication-service-" + fault
    elif fault == "missing":
        del raw["variant_scope"]
    elif fault in {"null", "cnn", "derived_pod", "list"}:
        raw["variant_scope"] = {"null": None, "cnn": "cnn_saved_lstm", "derived_pod": "graph_derived_pod", "list": ["graph_saved_gnn"]}[fault]
    elif fault == "shape":
        raw["execution_shape"] = "cnn_temporal_v1"
    elif fault == "component":
        raw["component"] = "FieldSurrogate"
    else:
        raw["roles"] = ["checkpoint"]
    path, digest = write_configuration(tmp_path, raw)
    original = path.read_bytes()
    with pytest.raises(S3PublicationConfigurationError):
        load_publication_config(path, sha256=digest)
    assert path.read_bytes() == original


@pytest.mark.parametrize("overrides", [dict(component="LSTMBlackbox"), dict(component="FieldSurrogate"),
    dict(component=None, execution_shape="cnn_temporal_v1"), dict(execution_shape="same_grid_temporal_v1"),
    dict(variant_scope="cnn_saved_lstm"), dict(variant_scope="graph_derived_pod_unreviewed")])
def test_direct_configuration_cannot_mix_saved_gnn_target_and_scope(tmp_path, overrides):
    from dsnnml.service.s3_publication_config import S3PublicationConfigurationError

    _, args = saved_gnn_files(tmp_path)
    with pytest.raises(S3PublicationConfigurationError):
        replace(args["config"], **overrides)


@pytest.mark.parametrize("fault", ["downgrade", "scope", "missing_scope", "component", "shape", "budget", "metadata_size", "v2_config"])
def test_rehashed_saved_gnn_intent_keeps_original_scope_and_budget(tmp_path, fault):
    from dsnnml.service.s3_publication_intent import S3PublicationIntentError

    root, args = saved_gnn_files(tmp_path)
    intent = freeze_publication_intent(**args)
    value = json.loads(intent.payload)
    expected = {k: v for k, v in args.items() if k != "files"}
    if fault == "downgrade":
        value["schema_version"] = "s3-publication-intent-v2"
        value.pop("variant_scope")
    elif fault == "scope":
        value["variant_scope"] = "graph_derived_pod"
    elif fault == "missing_scope":
        value.pop("variant_scope")
    elif fault == "component":
        value["component"] = "FieldSurrogate"
    elif fault == "shape":
        value["execution_shape"] = "cnn_temporal_v1"
    elif fault == "budget":
        value["manifest_budget_bytes"] += 1
    elif fault == "metadata_size":
        value["objects"]["inference_metadata"]["size_bytes"] = True
    else:
        expected["config"] = replace(args["config"], variant_scope=None)
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    original = {p.name: p.read_bytes() for p in root.iterdir()}
    with pytest.raises(S3PublicationIntentError):
        load_publication_intent(payload, checksum="sha256:" + hashlib.sha256(payload).hexdigest(), **expected)
    assert {p.name: p.read_bytes() for p in root.iterdir()} == original


def test_saved_gnn_config_does_not_enable_service_admission(tmp_path):
    from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
    from dsnnml.service.s3_publication_service import S3PublicationService
    from tests.service.test_s3_publication_service_cpu import MemoryS3

    _, args = saved_gnn_files(tmp_path)
    config, sdk = args["config"], MemoryS3()
    with S3RemoteArtifactStore(config.profile, client=sdk) as store:
        assert not S3PublicationService(config, store).matches(None, None, {})
    assert not sdk.puts and not sdk.objects


def test_saved_gnn_config_and_intent_match_independent_schemas(tmp_path):
    import jsonschema

    from tests.service.test_s3_cnn_variant_publication_contract import validate_schema

    root = Path(__file__).resolve().parents[2] / "contracts"
    raw = json.loads((root / "examples/s3-publication-saved-gnn-service.json").read_text("utf-8"))
    path, digest = write_configuration(tmp_path, raw)
    assert load_publication_config(path, sha256=digest).variant_scope == "graph_saved_gnn"
    validate_schema("s3-publication-service", raw, version="v7")
    _, args = saved_gnn_files(tmp_path)
    record = json.loads(freeze_publication_intent(**args).payload)
    validate_schema("s3-publication-intent", record, version="v7")
    for version in ("v2", "v3", "v4", "v5", "v6"):
        for name, value in (("s3-publication-service", raw), ("s3-publication-intent", record)):
            old = json.loads((root / (name + "-" + version + ".schema.json")).read_text("utf-8"))
            assert not jsonschema.Draft202012Validator(old).is_valid(value)
