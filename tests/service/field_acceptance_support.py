"""Original tiny field and temporal request builders without pytest imports."""

import json
import shutil
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef

ROOT = Path(__file__).resolve().parents[2]


def field_request(root):
    sample = ROOT / "sample_data/minimal_field_surrogate"
    request = json.loads((sample / "production_order.local.json").read_text("utf-8"))
    data = root / "original-fields.npz"
    shutil.copyfile(sample / "field_surrogate_training_minimal.npz", data)
    old = request["data_bindings"]["surrogate.training_data"]
    request["data_bindings"]["surrogate.training_data"] = ArtifactRef.from_local_file(
        old["artifact_id"], data, kind="dataset", format="npz", version=old["version"], metadata=old["metadata"]).to_dict()
    request["initialization_policy"] = "fresh"
    request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    return request, data


def graph_request(root):
    sample = ROOT / "sample_data/minimal_field_chain"
    body = json.loads((sample / "production_order.local.json").read_text("utf-8"))
    body["initialization_policy"] = "fresh"
    body["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = 1
    data = root / "source.npz"
    data.write_bytes((sample / "field_training_minimal.npz").read_bytes())
    for ref in body["data_bindings"].values():
        ref["uri"] = data.as_uri()
    return body, data


def temporal_request(root):
    sample = ROOT / "sample_data/minimal_same_grid_temporal"
    body = json.loads((sample / "production_order.local.json").read_text("utf-8"))
    body["initialization_policy"] = "fresh"
    body["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = 1
    data = root / "source.npz"
    data.write_bytes((sample / "snapshots_minimal.npz").read_bytes())
    body["data_bindings"]["pod.snapshots"]["uri"] = data.as_uri()
    return body, data
