"""VAR-02: new custom-source exports carry source-free original design facts."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from dsnnml.service.cnn_temporal_inference_metadata import validate_cnn_temporal_metadata
from tests.service.test_cnn_temporal_inference_metadata import (  # noqa: F401
    original_cnn,
    reader_args,
)
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import trained_source as trained_source

pytestmark = pytest.mark.parametrize("trained_source", [True], indirect=True, ids=["custom"])


def test_custom_cnn_original_description_preserves_definition_and_source_identity(original_cnn):  # noqa: F811
    root, order, source = original_cnn
    path = root / "inference_metadata.json"
    assert path.is_file(), "custom CNN must produce original v2 metadata, not acquire v4 publication authority"
    value = validate_cnn_temporal_metadata(**reader_args(original_cnn))
    source_order = json.loads((source / "order.json").read_bytes())
    definition = source_order["recipe_snapshot"]["nodes"][0]["parameters"]["component_definition"]
    assert value["schema_version"] == "cnn-temporal-inference-metadata-v2"
    assert value["cnn_source_evidence"]["structure"]["component_definition"] == definition
    assert value["lstm_structure"] == {"hidden_dims": [4, 3], "dropout": .2}
    assert value["geometry"]["spatial_shape"] == [3, 4]
    assert value["inference"]["flatten_order"] == "time_then_NCHW_C_order"
    assert value["cnn_source"]["source_identity"] == order["recipe_snapshot"]["nodes"][0]["parameters"]["expected_source_identity"]
    import jsonschema

    contracts = Path(__file__).resolve().parents[2] / "contracts"
    schema = json.loads((contracts / "cnn-temporal-inference-metadata-v2.schema.json").read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(schema).validate(value)
    legacy = json.loads((contracts / "cnn-temporal-inference-metadata-v1.schema.json").read_text())
    assert not jsonschema.Draft202012Validator(legacy).is_valid(value)


def test_custom_cnn_description_can_be_rechecked_without_source_or_dataset(original_cnn):  # noqa: F811
    from dsnnml.domain.artifacts import ArtifactRef

    root, order, parent = original_cnn
    data = ArtifactRef.from_value(order["data_bindings"]["cnn.training_data"]).local_path(verify_checksum=False)
    args = reader_args(original_cnn)
    original = validate_cnn_temporal_metadata(**args)
    before = files(root), files(parent)
    held_data, held_parent = data.with_suffix(".held"), parent.with_name(parent.name + "-held")
    data.rename(held_data)
    try:
        parent.rename(held_parent)
        try:
            assert validate_cnn_temporal_metadata(**args) == original
            assert not data.exists() and not parent.exists() and files(root) == before[0]
        finally:
            held_parent.rename(parent)
    finally:
        held_data.rename(data)
    assert (files(root), files(parent)) == before


@pytest.mark.parametrize("fault", ["definition", "definition_digest", "normalization", "feature", "lstm", "shape", "version"])
def test_rehashed_variant_description_cannot_change_original_facts(original_cnn, fault):  # noqa: F811
    args = reader_args(original_cnn)
    path = args["root"] / "inference_metadata.json"
    original = path.read_bytes()
    value = json.loads(original)
    source = value["cnn_source_evidence"]
    if fault == "definition":
        source["structure"]["component_definition"]["component_id"] = "custom:other"
    elif fault == "definition_digest":
        source["structure"]["component_definition"]["definition_sha256"] = "0" * 64
    elif fault == "normalization":
        source["input_mean"][0] += 1
    elif fault == "feature":
        source["feature_contract"]["output_shape"][1] += 1
    elif fault == "lstm":
        value["lstm_structure"]["hidden_dims"] = [4]
    elif fault == "shape":
        value["geometry"]["spatial_shape"] = [3, 4, 5]
    else:
        value["schema_version"] = "cnn-temporal-inference-metadata-v1"
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    try:
        path.write_bytes(raw)
        args["receipt"] = dict(path=path.name, size_bytes=len(raw), checksum="sha256:" + hashlib.sha256(raw).hexdigest())
        with pytest.raises(ValueError):
            validate_cnn_temporal_metadata(**args)
        assert path.read_bytes() == raw
    finally:
        path.write_bytes(original)


def test_custom_cnn_annotated_onnx_matches_native_batch1_2_4(original_cnn):  # noqa: F811
    import onnxruntime as ort
    import torch

    from dsnnml.models.cnn_temporal import FrozenCNNLSTM
    from dsnnml.service.cnn_temporal_source import load_cnn_temporal_source
    from dsnnml.service.parent_snapshot import decode_snapshot_bytes

    root, order, parent = original_cnn
    snapshot = decode_snapshot_bytes((root / "cnn_temporal/model.pt").read_bytes())
    parameters = order["recipe_snapshot"]["metadata"]["cnn_temporal_data"]
    binding = order["data_bindings"]["cnn.training_data"]
    encoder, _ = load_cnn_temporal_source(parent, parameters, binding["checksum"][7:],
        expected_source_identity=order["recipe_snapshot"]["nodes"][0]["parameters"]["expected_source_identity"])
    model = FrozenCNNLSTM(encoder, parameters["sequence_length"],
        torch.tensor(snapshot["source"]["target_mean"]), torch.tensor(snapshot["source"]["target_scale"]),
        hidden_dims=[4, 3], dropout=.2).eval()
    model.load_state_dict(snapshot["state_dict"], strict=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession((root / "onnx/blackbox_step.onnx").read_bytes(),
                                    sess_options=options, providers=["CPUExecutionProvider"])
    for batch in (1, 2, 4):
        x = np.linspace(-.2, 1.3, batch * model.input_width, dtype=np.float32).reshape(batch, model.input_width)
        actual = session.run(None, {"grid_history": x})[0]
        with torch.no_grad():
            expected = model(torch.from_numpy(x)).numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        individual = np.concatenate([session.run(None, {"grid_history": row[None]})[0] for row in x])
        np.testing.assert_allclose(actual, individual, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("fault", ["definition", "normalization", "lstm", "duplicate_version"])
def test_rehashed_model_and_description_cannot_forge_source_evidence(original_cnn, tmp_path, fault):  # noqa: F811
    import onnx

    from dsnnml.service.cnn_temporal_inference_metadata import FACTS_KEY, VARIANT_FACTS_KEY

    root, order, _ = original_cnn
    model = onnx.load_model_from_string((root / "onnx/blackbox_step.onnx").read_bytes())
    entry = next(item for item in model.metadata_props if item.key == VARIANT_FACTS_KEY)
    facts = json.loads(entry.value)
    if fault == "definition":
        facts["cnn_source_evidence"]["structure"]["component_definition"]["component_id"] = "custom:forged"
    elif fault == "normalization":
        facts["cnn_source_evidence"]["input_mean"][0] += 1
    elif fault == "lstm":
        facts["lstm_structure"]["hidden_dims"] = [4]
    else:
        duplicate = model.metadata_props.add()
        duplicate.key, duplicate.value = FACTS_KEY, "{}"
    entry.value = json.dumps(facts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    payload = model.SerializeToString()
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(payload)
    value = json.loads((root / "inference_metadata.json").read_bytes())
    value.update(cnn_source_evidence=facts["cnn_source_evidence"], lstm_structure=facts["lstm_structure"])
    value["model"] = dict(size_bytes=len(payload), checksum="sha256:" + hashlib.sha256(payload).hexdigest())
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    path = tmp_path / "inference_metadata.json"
    path.write_bytes(raw)
    before = files(root), files(tmp_path)
    with pytest.raises(ValueError):
        validate_cnn_temporal_metadata(root=tmp_path, model_path=model_path, order=order, source_run_id=root.name,
            receipt=dict(path=path.name, size_bytes=len(raw), checksum="sha256:" + hashlib.sha256(raw).hexdigest()))
    assert (files(root), files(tmp_path)) == before
