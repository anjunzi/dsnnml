"""VAR-03 storage contracts; no model or remote service qualification."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from dsnnml.service.s3_publication_config import load_publication_config
from dsnnml.service.s3_publication_intent import freeze_publication_intent, load_publication_intent
from tests.service.test_s3_cnn_variant_publication_contract import variant_configuration
from tests.service.test_s3_publication_config import write_configuration


def saved_configuration():
    return dict(variant_configuration(), schema_version="s3-publication-service-v6",
                variant_scope="cnn_saved_lstm")


def saved_files(tmp_path):
    path, digest = write_configuration(tmp_path, saved_configuration())
    config = load_publication_config(path, sha256=digest)
    root = tmp_path / "original-run"
    root.mkdir()
    for name, content in (("model.onnx", b"abc"), ("card.json", b"{}"), ("metadata.json", b"1234")):
        (root / name).write_bytes(content)
    return root, dict(config=config, source_root=root, source_run_id="original-run", order_id="original-order",
                     order_checksum="sha256:" + "a" * 64,
                     files=dict(model="model.onnx", model_card="card.json", inference_metadata="metadata.json"))


def test_saved_lstm_intent_has_independent_version_and_scope(tmp_path):
    _, arguments = saved_files(tmp_path)
    config = arguments["config"]
    assert config.contract_version == "v6" and config.component is None
    assert config.target_identity == {"execution_shape": "cnn_temporal_v1", "variant_scope": "cnn_saved_lstm"}
    intent = freeze_publication_intent(**arguments)
    raw = json.loads(intent.payload)
    assert raw["schema_version"] == "s3-publication-intent-v6"
    assert raw["variant_scope"] == "cnn_saved_lstm" and raw["total_source_bytes"] == 9
    assert intent.state_contract == "s3-run-publication-v6"
    expected = {key: value for key, value in arguments.items() if key != "files"}
    assert load_publication_intent(intent.payload, checksum=intent.checksum, **expected) == intent


@pytest.mark.parametrize("failure_stage", ["preparation", "metadata", "repeated_metadata"])
def test_saved_lstm_repository_preserves_original_budget_and_ancestors(tmp_path, failure_stage):
    from tests.service.test_s3_cnn_variant_publication_contract import (
        test_variant_repository_preserves_scope_budget_and_ancestors_across_failure as verify,
    )

    verify(tmp_path, failure_stage, files_factory=saved_files, version="v6", scope="cnn_saved_lstm")


@pytest.mark.parametrize("fault", ["v1", "v2", "v3", "v4", "v5", "missing", "null", "v5_scope", "list", "shape", "component", "checkpoint"])
def test_saved_lstm_configuration_rejects_downgrade_and_scope_substitution(tmp_path, fault):
    from dsnnml.service.s3_publication_config import S3PublicationConfigurationError

    raw = saved_configuration()
    if fault in {"v1", "v2", "v3", "v4", "v5"}:
        raw["schema_version"] = "s3-publication-service-" + fault
    elif fault == "missing":
        del raw["variant_scope"]
    elif fault in {"null", "v5_scope", "list"}:
        raw["variant_scope"] = {"null": None, "v5_scope": "custom_cnn_preset_lstm", "list": ["cnn_saved_lstm"]}[fault]
    elif fault == "shape":
        raw["execution_shape"] = "same_grid_temporal_v1"
    elif fault == "component":
        raw["component"] = "LSTMBlackbox"
    else:
        raw["roles"] = ["checkpoint"]
    path, digest = write_configuration(tmp_path, raw)
    before = path.read_bytes()
    with pytest.raises(S3PublicationConfigurationError):
        load_publication_config(path, sha256=digest)
    assert path.read_bytes() == before


@pytest.mark.parametrize("fault", ["downgrade_v4", "downgrade_v5", "scope", "missing_scope", "shape", "budget", "metadata_size", "v4_config", "v5_config"])
def test_rehashed_saved_lstm_intent_retains_original_scope_and_budget(tmp_path, fault):
    from dsnnml.service.s3_publication_intent import S3PublicationIntentError

    root, arguments = saved_files(tmp_path)
    intent = freeze_publication_intent(**arguments)
    value = json.loads(intent.payload)
    expected = {key: value for key, value in arguments.items() if key != "files"}
    if fault.startswith("downgrade_"):
        value["schema_version"] = "s3-publication-intent-" + fault.split("_")[1]
    elif fault == "scope":
        value["variant_scope"] = "custom_cnn_preset_lstm"
    elif fault == "missing_scope":
        del value["variant_scope"]
    elif fault == "shape":
        value["execution_shape"] = "same_grid_temporal_v1"
    elif fault == "budget":
        value["manifest_budget_bytes"] += 1
    elif fault == "metadata_size":
        value["objects"]["inference_metadata"]["size_bytes"] = True
    else:
        scope = None if fault == "v4_config" else "custom_cnn_preset_lstm"
        expected["config"] = replace(arguments["config"], variant_scope=scope)
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    with pytest.raises(S3PublicationIntentError):
        load_publication_intent(payload, checksum="sha256:" + hashlib.sha256(payload).hexdigest(), **expected)
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before


def test_saved_lstm_configuration_is_not_service_admission(tmp_path):
    from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
    from dsnnml.service.s3_publication_service import S3PublicationService
    from tests.service.test_s3_publication_service_cpu import MemoryS3

    _, arguments = saved_files(tmp_path)
    config, sdk = arguments["config"], MemoryS3()
    with S3RemoteArtifactStore(config.profile, client=sdk) as store:
        assert not S3PublicationService(config, store).matches(None, None, {})
    assert not sdk.puts and not sdk.objects


def test_saved_lstm_configuration_and_intent_match_standalone_schemas(tmp_path):
    from tests.service.test_s3_cnn_variant_publication_contract import validate_schema

    root = Path(__file__).resolve().parents[2] / "contracts"
    raw = json.loads((root / "examples/s3-publication-cnn-saved-lstm-service.json").read_text(encoding="utf-8"))
    path, digest = write_configuration(tmp_path, raw)
    assert load_publication_config(path, sha256=digest).variant_scope == "cnn_saved_lstm"
    validate_schema("s3-publication-service", raw, version="v6")
    _, arguments = saved_files(tmp_path)
    validate_schema("s3-publication-intent", json.loads(freeze_publication_intent(**arguments).payload), version="v6")
