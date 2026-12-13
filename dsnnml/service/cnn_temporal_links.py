"""Read-only identity links; no NPZ decoding, source loading or graph execution."""

import hashlib
import itertools
import json
import re

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cnn_temporal_graph import normalize_cnn_temporal_recipe
from dsnnml.domain.cnn_temporal_initialization import bind_fresh_order


def inspect_temporal_links(info, order, root, read, card):
    recipe = normalize_cnn_temporal_recipe(order["recipe_snapshot"])
    cnn, lstm = recipe["nodes"]
    source = cnn["parameters"]
    key = cnn["node_id"] + ".training_data"
    if set(order["data_bindings"]) != {key}:
        raise ValueError("invalid_runtime_binding")
    artifact = ArtifactRef.from_value(order["data_bindings"][key]).to_dict()
    runtime, evidence = read(root / "cnn_temporal_runtime.json", 1024 * 1024, metadata=True)
    expected = bind_fresh_order({"contract": "cnn_temporal_v1", "run_id": root.name, "recipe_snapshot": recipe,
                   "artifact": artifact, "resume_source_run_id": info.get("source_job_id") or None},
                   order["order_id"] if order.get("initialization_policy") == "fresh" else None)
    device = info.get("device", "cpu")
    if device != "cpu":
        expected["training_device"] = device
    if runtime != expected or card["training"].get("device", "cpu") != device:
        raise ValueError("runtime_order_mismatch")
    files = [{"relative_path": "cnn_temporal_runtime.json", "status": "files_verified", **evidence}]
    parameters = recipe["metadata"]["cnn_temporal_data"]
    checksum = artifact["checksum"]
    if not re.fullmatch("sha256:[0-9a-f]{64}", checksum):
        raise ValueError("invalid_dataset_digest")
    dataset = hashlib.sha256(json.dumps({"contract": "cnn-grid-sequence-v1", "file_sha256": checksum[7:],
        "parameters": parameters}, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    if (card["source_identity"] != source["expected_source_identity"] or card["dataset_identity"] != dataset
            or card["input"]["parameters"] != parameters):
        raise ValueError("card_source_dataset_mismatch")
    stage_root = root / "stages"
    if stage_root.resolve(strict=True) != stage_root.absolute() or not stage_root.is_dir():
        raise ValueError("unsafe_stage_directory")
    entries = list(itertools.islice(stage_root.iterdir(), 65))
    if len(entries) > 64:
        raise ValueError("too_many_stage_entries")
    stages = {}
    for path in entries:
        if path.suffix != ".json":
            continue
        stage, evidence = read(path, 2 * 1024 * 1024, metadata=True)
        if not isinstance(stage, dict):
            raise ValueError("invalid_stage")
        node_id = stage.get("node_id")
        if node_id not in {cnn["node_id"], lstm["node_id"]}:
            continue
        node, stage_id = (cnn, "stage-1") if node_id == cnn["node_id"] else (lstm, "stage-2")
        if (node_id in stages or stage.get("status") != "succeeded" or stage.get("stage_id") != stage_id
                or stage.get("component") != node["component"]
                or stage.get("execution_runtime", {}).get("run_id") != root.name):
            raise ValueError("stage_identity_mismatch")
        stages[node_id] = stage
        files.append({"relative_path": path.relative_to(root).as_posix(), "status": "files_verified", **evidence})
    if set(stages) != {cnn["node_id"], lstm["node_id"]}:
        raise ValueError("missing_completed_stage")
    first, second = stages[cnn["node_id"]], stages[lstm["node_id"]]
    feature = first["output_artifacts"]["features"]
    feature_path = root / "cnn_temporal_features.npz"
    if (first["inputs"] != {"training_data": artifact} or second["inputs"] != {"features": feature}
            or feature["uri"] != feature_path.as_uri() or feature["kind"] != "stage_output" or feature["format"] != "npz"
            or feature["metadata"]["contract"] != "cnn-temporal-feature-stage-v1"
            or first["artifacts"]["features"] != str(feature_path)
            or first["outputs"]["summary"]["source_identity"] != source["expected_source_identity"]
            or first["outputs"]["summary"]["stage_identity"] != feature["metadata"]["stage_identity"]
            or not re.fullmatch("[0-9a-f]{64}", feature["metadata"]["stage_identity"])):
        raise ValueError("feature_link_mismatch")
    _, evidence = read(feature_path, 65 * 1024 * 1024 + 4096)
    if (feature["checksum"] != "sha256:" + evidence["sha256"]
            or first["artifact_integrity"]["features"] != {"path": str(feature_path), **evidence}):
        raise ValueError("feature_digest_mismatch")
    files.append({"relative_path": feature_path.name, "status": "files_verified", **evidence})
    return files
