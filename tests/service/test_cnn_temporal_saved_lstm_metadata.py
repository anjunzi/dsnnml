"""VAR-03 original saved-LSTM identity through existing production HTTP."""

import hashlib
import json
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.cnn_temporal_inference_metadata import validate_cnn_temporal_metadata
from tests.service.test_cnn_temporal_component_api import custom_request
from tests.service.test_cnn_temporal_inference_metadata import reader_args
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_s3_cnn_temporal_output_http import cnn_outputs, cnn_request
from tests.service.test_s3_production_inputs import terminal


@pytest.fixture(scope="module")
def original_lstm(trained_source, tmp_path_factory):
    root = tmp_path_factory.mktemp("saved-lstm-metadata")
    outputs, sdk = cnn_outputs(root)
    with outputs.store, TestClient(create_app(jobs_dir=trained_source.parent, s3_outputs=outputs)) as api:
        body = cnn_request(api, trained_source, root)
        body["recipe_snapshot"]["nodes"][1]["parameters"] = dict(
            custom_request()["graph"]["nodes"][1]["parameters"], epochs=1)
        preflight = api.post("/production-orders/validate", json=body)
        assert preflight.status_code == 200 and preflight.json()["submission_ready"], preflight.text
        response = api.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        run = response.json()["job_id"]
        done = terminal(api, run)
        assert done["status"] == "succeeded" and done.get("publication") is None, done
        order = api.get(f"/production-orders/{done['order_id']}").json()["order"]
        assert not sdk.puts and not sdk.objects
    return trained_source.parent / run, order, trained_source


def test_original_saved_lstm_definition_is_not_flattened_away(original_lstm):
    root, order, source = original_lstm
    path = root / "inference_metadata.json"
    assert path.is_file(), "saved LSTM must retain its original definition in inference metadata"
    value = validate_cnn_temporal_metadata(**reader_args(original_lstm))
    assert value["schema_version"] == "cnn-temporal-inference-metadata-v3"
    assert value["lstm_definition"] == order["recipe_snapshot"]["nodes"][1]["parameters"]["component_definition"]
    assert value["lstm_structure"] == {"hidden_dims": [4, 3], "dropout": .2}
    assert value["cnn_source_evidence"]["source_job_id"] == source.name
    source_order = json.loads((source / "order.json").read_bytes())
    original_definition = source_order["recipe_snapshot"]["nodes"][0]["parameters"].get("component_definition")
    assert value["cnn_source_evidence"]["structure"].get("component_definition") == original_definition
    assert value["inference"]["training_resume_supported"] is False


def test_saved_lstm_metadata_schema_matches_original(original_lstm):
    import jsonschema

    value = validate_cnn_temporal_metadata(**reader_args(original_lstm))
    path = Path(__file__).resolve().parents[2] / "contracts/cnn-temporal-inference-metadata-v3.schema.json"
    schema = json.loads(path.read_text("utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(schema).validate(value)


def test_saved_lstm_source_free_reader_preserves_original_files(original_lstm):
    from tests.service.test_cnn_temporal_variant_metadata import (
        test_custom_cnn_description_can_be_rechecked_without_source_or_dataset,
    )

    test_custom_cnn_description_can_be_rechecked_without_source_or_dataset(original_lstm)


def test_saved_lstm_batch1_2_4_native_and_onnx_match(original_lstm):
    from tests.service.test_cnn_temporal_variant_metadata import (
        test_custom_cnn_annotated_onnx_matches_native_batch1_2_4,
    )

    test_custom_cnn_annotated_onnx_matches_native_batch1_2_4(original_lstm)


def test_saved_lstm_unstamped_old_export_is_not_backfilled(original_lstm, tmp_path):
    from types import SimpleNamespace

    from dsnnml.service.cnn_temporal_inference_metadata import write_cnn_temporal_metadata
    from dsnnml.service.node_runner import NodeRuntimeResources
    from tests.service.test_cnn_temporal_source import files

    root, order, _ = original_lstm
    model = onnx.load_model_from_string((root / "onnx/blackbox_step.onnx").read_bytes())
    del model.metadata_props[:]
    path = tmp_path / "legacy.onnx"
    path.write_bytes(model.SerializeToString())
    runtime = NodeRuntimeResources.from_local_workspace(root.name, tmp_path, device="cpu",
                                                        metadata={"production_order": order})
    before = files(root), files(tmp_path)
    assert write_cnn_temporal_metadata(SimpleNamespace(runtime=runtime), model_path=path) is None
    assert not (tmp_path / "inference_metadata.json").exists()
    assert (files(root), files(tmp_path)) == before


@pytest.mark.parametrize("fault", ["identity", "digest", "width", "missing_definition", "downgrade", "duplicate"])
def test_rehashed_saved_lstm_model_and_metadata_cannot_replace_original_definition(original_lstm, tmp_path, fault):
    from dsnnml.domain.lstm_architecture import validate_lstm_definition
    from dsnnml.service.cnn_temporal_inference_metadata import (
        SAVED_LSTM_FACTS_KEY,
        VARIANT_FACTS_KEY,
    )
    from tests.service.test_cnn_temporal_source import files

    root, order, _ = original_lstm
    model = onnx.load_model_from_string((root / "onnx/blackbox_step.onnx").read_bytes())
    entry = next(p for p in model.metadata_props if p.key == SAVED_LSTM_FACTS_KEY)
    facts = json.loads(entry.value)
    value = json.loads((root / "inference_metadata.json").read_bytes())
    if fault in {"identity", "width"}:
        definition = facts["lstm_definition"]
        definition.pop("definition_sha256")
        if fault == "identity":
            definition["component_id"] = "custom:different-valid-definition"
        else:
            definition["architecture"]["hidden_dims"] = [3, 4]
            facts["lstm_structure"]["hidden_dims"] = [3, 4]
        facts["lstm_definition"] = validate_lstm_definition(definition, require_digest=False)
    elif fault == "digest":
        facts["lstm_definition"]["definition_sha256"] = "0" * 64
    elif fault in {"missing_definition", "downgrade"}:
        facts.pop("lstm_definition")
        value.pop("lstm_definition")
        if fault == "downgrade":
            entry.key = VARIANT_FACTS_KEY
            value["schema_version"] = "cnn-temporal-inference-metadata-v2"
    else:
        duplicate = model.metadata_props.add()
        duplicate.key, duplicate.value = VARIANT_FACTS_KEY, "{}"
    entry.value = json.dumps(facts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if "lstm_definition" in facts:
        value["lstm_definition"] = facts["lstm_definition"]
    value["lstm_structure"] = facts["lstm_structure"]
    payload = model.SerializeToString()
    path = tmp_path / "model.onnx"
    path.write_bytes(payload)
    value["model"] = dict(size_bytes=len(payload), checksum="sha256:" + hashlib.sha256(payload).hexdigest())
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    metadata = tmp_path / "inference_metadata.json"
    metadata.write_bytes(raw)
    before = files(root), files(tmp_path)
    with pytest.raises(ValueError):
        validate_cnn_temporal_metadata(root=tmp_path, model_path=path, order=order, source_run_id=root.name,
            receipt=dict(path=metadata.name, size_bytes=len(raw), checksum="sha256:" + hashlib.sha256(raw).hexdigest()))
    assert (files(root), files(tmp_path)) == before
