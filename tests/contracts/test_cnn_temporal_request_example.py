"""Request preparation is local, immutable and never a submission permit."""

import copy
import json
import subprocess
import sys

import pytest

from tests.service.test_cnn_temporal_component_api import custom_request


def inputs():
    # Transport fixtures, NOT proof that this synthetic source was trained.
    validation = {"artifact": {"artifact_id": "sequence", "kind": "dataset", "format": "npz",
        "uri": "file:///not-read/sequence.npz", "checksum": "sha256:" + "a" * 64,
        "version": "v1", "metadata": {"contract_id": "cnn-grid-sequence-v1",
            "input_variables": ["temperature", "pressure"], "target_variables": ["next_temperature"]}},
        "parameters": {"spatial_dimension": 1, "grid_length": 7,
            "input_variables": ["temperature", "pressure"], "target_variables": ["next_temperature"],
            "sequence_length": 2, "stride": 1, "sample_period_seconds": .5}}
    preview = {"valid": True, "error_items": [], "production_training_supported": True,
        "report": {"source": {"source_job_id": "cnn-source", "source_identity": "b" * 64,
            "source_weights_verified": True, "production_training_supported": True},
            "data": {"artifact_id": "sequence", "dataset_version": "v1", "file_sha256": "a" * 64,
                     "contract_id": "cnn-grid-sequence-v1", "parameters": copy.deepcopy(validation["parameters"])}}}
    definition = custom_request()["graph"]["nodes"][1]["parameters"]["component_definition"]
    return validation, preview, definition


def test_prepared_order_keeps_saved_definition_and_pinned_source_without_reading_data():
    from scripts.prepare_cnn_temporal_requests import build_requests

    args = inputs()
    original = copy.deepcopy(args)
    payloads = build_requests(*args)
    order = payloads["production-order.json"]
    assert order["device"] == "cpu" and order["requested_delivery_format"] == "onnx"
    assert order["initialization_policy"] == "fresh"
    assert order["data_bindings"] == {"cnn.training_data": args[0]["artifact"]}
    nodes = order["recipe_snapshot"]["nodes"]
    assert nodes[0]["parameters"] == {"source_job_id": "cnn-source", "expected_source_identity": "b" * 64}
    assert nodes[1]["parameters"]["component_definition"] == args[2]
    assert not {"hidden_dims", "dropout"} & set(nodes[1]["parameters"])
    assert nodes[1]["parameters"]["epochs"] == 1
    assert args == original
    # Returned mutable requests must not mutate the caller's saved version.
    nodes[1]["parameters"]["component_definition"]["component_version"] = "changed"
    assert args == original


@pytest.mark.parametrize("fault", ["invalid_preview", "coerced_valid", "errors", "unverified", "unsupported",
    "artifact_id", "version", "checksum", "window", "contract", "variables", "source_id", "source_digest",
    "definition_digest", "definition_layers"])
def test_preparation_rejects_inconsistent_preview_or_unsupported_definition(fault):
    from scripts.prepare_cnn_temporal_requests import build_requests

    validation, preview, definition = inputs()
    if fault == "invalid_preview":
        preview["valid"] = False
    elif fault == "coerced_valid":
        preview["valid"] = 1
    elif fault == "errors":
        preview["error_items"] = [{"code": "SOURCE_INVALID"}]
    elif fault == "unverified":
        preview["report"]["source"]["source_weights_verified"] = False
    elif fault == "unsupported":
        preview["production_training_supported"] = False
    elif fault in {"artifact_id", "version", "checksum"}:
        validation["artifact"][fault] = "sha256:" + "c" * 64 if fault == "checksum" else "changed"
    elif fault == "window":
        validation["parameters"]["sequence_length"] = 3
    elif fault == "contract":
        validation["artifact"]["metadata"]["contract_id"] = "grid-supervised-v1"
    elif fault == "variables":
        validation["artifact"]["metadata"]["input_variables"].reverse()
    elif fault == "source_id":
        preview["report"]["source"]["source_job_id"] = "../source"
    elif fault == "source_digest":
        preview["report"]["source"]["source_identity"] = "not-a-digest"
    elif fault == "definition_digest":
        definition.pop("definition_sha256")
    else:
        from dsnnml.domain.lstm_architecture import validate_lstm_definition

        definition.pop("definition_sha256")
        definition["architecture"]["hidden_dims"] = [4] * 5
        definition = validate_lstm_definition(definition, require_digest=False)
    original = copy.deepcopy((validation, preview, definition))
    with pytest.raises(ValueError):
        build_requests(validation, preview, definition)
    assert (validation, preview, definition) == original


def test_cli_reads_bom_json_emits_complete_pack_and_refuses_overwrite(tmp_path):
    paths = [tmp_path / name for name in ("validation.json", "preview.json", "definition.json")]
    for path, value in zip(paths, inputs()):
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8-sig")
    output = tmp_path / "requests"
    command = [sys.executable, "-B", "-m", "scripts.prepare_cnn_temporal_requests",
        "--validation-request", str(paths[0]), "--source-validation", str(paths[1]),
        "--component-definition", str(paths[2]), "--output-dir", str(output)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "no data read, HTTP submission or training" in result.stdout
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    assert set(before) == {"production-order.json", "graph-validation.json", "source-graph-validation.json", "retry.json", "retrain.json"}
    replay = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert replay.returncode != 0
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before
    guard = """import json, sys, numpy as np, torch
def forbidden(*args, **kwargs):
    raise AssertionError('request preparation used a numerical/model/device operation')
torch.nn.Module.__init__ = forbidden
np.load = forbidden
torch.load = forbidden
for name in ('is_available', 'device_count', 'current_device', 'init', '_lazy_init'):
    setattr(torch.cuda, name, forbidden)
from scripts.prepare_cnn_temporal_requests import build_requests
values = [json.load(open(path, encoding='utf-8-sig')) for path in sys.argv[1:]]
assert len(build_requests(*values)) == 5
"""
    pure = subprocess.run([sys.executable, "-B", "-c", guard, *map(str, paths)],
        capture_output=True, text=True, timeout=30)
    assert pure.returncode == 0, pure.stderr
