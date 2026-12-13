"""Check release inputs without building a bundle, wheel or numerical model."""

import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import jsonschema
import pytest
import tomli

from dsnnml.service.s3_publication_config import load_publication_config
from dsnnml.service.s3_publication_intent import freeze_publication_intent
from scripts.build_release_bundle import collect_files

ROOT = Path(__file__).resolve().parents[2]
CASES = (
    ("s3-publication-service.json", "v1", "component", "LSTMBlackbox"),
    ("s3-publication-field-service.json", "v2", "component", "FieldSurrogate"),
    ("s3-publication-graph-field-service.json", "v2", "component", "GNNTopologyModel"),
    ("s3-publication-temporal-service.json", "v3", "execution_shape", "same_grid_temporal_v1"),
    ("s3-publication-cnn-temporal-service.json", "v4", "execution_shape", "cnn_temporal_v1"),
)


def validator(kind, version):
    suffix = "" if version == "v1" else "-" + version
    schema = json.loads((ROOT / "contracts" / (kind + suffix + ".schema.json")).read_text("utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


@pytest.mark.parametrize("name,version,identity_key,identity", CASES)
def test_documented_output_examples_freeze_in_their_own_contract(
        tmp_path, name, version, identity_key, identity):
    """Real loaders, dummy local bytes; no network, Run or training qualification."""
    path = ROOT / "contracts/examples" / name
    before = path.read_bytes()
    raw = json.loads(before)
    validator("s3-publication-service", version).validate(raw)
    profile = raw["profile"]
    assert urlsplit(profile["endpoint_url"]).hostname == "storage.example.invalid"
    assert profile.get("ca_bundle") is None
    config = load_publication_config(path, sha256=hashlib.sha256(before).hexdigest())
    assert config.contract_version == version
    assert config.target_identity == {identity_key: identity}
    assert config.roles == (("model", "model_card", "manifest") if version == "v1"
                            else ("model", "model_card", "inference_metadata", "manifest"))
    files = {"model": "model.onnx", "model_card": "card.json"}
    if version != "v1":
        files["inference_metadata"] = "inference.json"
    for role, filename in files.items():
        (tmp_path / filename).write_bytes(b"synthetic model" if role == "model" else b"{}")
    original = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    intent = freeze_publication_intent(
        config=config, source_root=tmp_path, source_run_id="resource-check",
        order_id="resource-order", order_checksum="sha256:" + "a" * 64, files=files)
    record = json.loads(intent.payload)
    validator("s3-publication-intent", version).validate(record)
    assert record[identity_key] == identity
    assert set(record["objects"]) == set(files)
    for other in ("v1", "v2", "v3", "v4"):
        if other != version:
            assert not validator("s3-publication-service", other).is_valid(raw)
            assert not validator("s3-publication-intent", other).is_valid(record)
    assert path.read_bytes() == before
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == original


def test_dynamic_storage_examples_match_bounded_contracts(tmp_path):
    from dsnnml.service.s3_service_config import load_s3_config

    for name, loader in (("s3-production-service-v2", load_s3_config),
                         ("s3-publication-service-v9", load_publication_config)):
        example = ROOT / "contracts/examples" / (name + ".json")
        data = json.loads(example.read_bytes())
        schema = json.loads((ROOT / "contracts" / (name + ".schema.json")).read_bytes())
        jsonschema.validate(data, schema)
        if loader is load_s3_config:
            assert data["cache_root"] == "/var/lib/dsnnml/cache"
            data["cache_root"] = str(tmp_path / "cache")  # host-native absolute path
            example = tmp_path / "input.json"
            example.write_bytes(json.dumps(data).encode())
        parsed = loader(example, sha256=hashlib.sha256(example.read_bytes()).hexdigest())
        assert parsed.profile.max_object_bytes == 1024**3
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.validate(dict(data, secret_key="not-permitted"), schema)


def test_s3_reference_resources_are_selected_without_building_archive():
    selected = {path.relative_to(ROOT).as_posix() for path in collect_files(ROOT)}
    required = {"contracts/examples/" + case[0] for case in CASES}
    for version in ("v1", "v2", "v3", "v4"):
        suffix = "" if version == "v1" else "-" + version
        for kind in ("s3-publication-service", "s3-publication-intent",
                     "s3-run-manifest", "s3-run-publication"):
            required.add("contracts/" + kind + suffix + ".schema.json")
    required.update({
        "contracts/examples/s3-production-service-v2.json",
        "contracts/examples/s3-publication-service-v9.json",
        "deployment/docker/compose.offline.s3.yaml",
        "contracts/s3-production-service.schema.json",
        "contracts/s3-publication-preparation.schema.json",
        "contracts/s3-publication-handoff.schema.json",
        "contracts/s3-publication-execution.schema.json",
        "contracts/s3-publication-retry.schema.json",
        "contracts/s3-publication-settlement.schema.json",
        "contracts/s3-preparation-settlement.schema.json",
        "design/对象存储接入方案与开发计划.md",
        "dsnnml/domain/dataset-contracts.json",
        "contracts/dataset-contracts.json",
        "sample_data/README.md",
    })
    assert required <= selected, sorted(required - selected)
    assert not any(name.split("/", 1)[0] in {
        ".artifact-work", "outputs", ".aws", ".venv38", ".venv312", ".git",
    } for name in selected)


def test_runtime_dataset_resource_is_declared_for_wheel_and_matches_contract():
    """Declaration check only: not evidence of a built/installed wheel."""
    metadata = tomli.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    packages = metadata["tool"]["setuptools"]
    assert "dsnnml*" in packages["packages"]["find"]["include"]
    assert "dataset-contracts.json" in packages["package-data"]["dsnnml.domain"]
    packaged = ROOT / "dsnnml/domain/dataset-contracts.json"
    public = ROOT / "contracts/dataset-contracts.json"
    assert json.loads(packaged.read_text("utf-8")) == json.loads(public.read_text("utf-8"))
