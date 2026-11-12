"""Current source file evidence only; cannot recompute frozen encoder identity."""

import itertools
import re


def inspect_source_files(source_id, root, read, lookup):
    if (not isinstance(source_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", source_id)
            or source_id in {".", "..", root.name}):
        raise ValueError("invalid_source_run")
    if lookup is None:
        raise ValueError("source_record_unavailable")
    info, order = lookup(source_id)
    if not isinstance(info, dict) or info.get("job_id") != source_id or info.get("status") != "succeeded":
        raise ValueError("source_not_succeeded")
    parent = root.parent / source_id
    if parent.resolve(strict=True) != parent.absolute() or not parent.is_dir():
        raise ValueError("unsafe_source_directory")
    files = []
    def record(path, limit, metadata=False):
        value, evidence = read(parent / path, limit, metadata=metadata)
        files.append({"source_job_id": source_id, "relative_path": path, "status": "files_verified", **evidence})
        return value, evidence
    local_order, _ = record("order.json", 8 * 1024 * 1024, True)
    status, _ = record("status.json", 8 * 1024 * 1024, True)
    if local_order != order or status.get("job_id") != source_id or status.get("status") != "succeeded":
        raise ValueError("source_record_mismatch")
    nodes = order["recipe_snapshot"]["nodes"]
    if (not isinstance(nodes, list) or len(nodes) != 1 or nodes[0]["component"] != "CNNFieldEncoder"
            or not isinstance(nodes[0]["parameters"], dict) or "hpo" in nodes[0]["parameters"]):
        raise ValueError("source_not_standalone_cnn")
    stages_root = parent / "stages"
    if stages_root.resolve(strict=True) != stages_root.absolute() or not stages_root.is_dir():
        raise ValueError("unsafe_source_stages")
    entries = list(itertools.islice(stages_root.iterdir(), 65))
    if len(entries) > 64:
        raise ValueError("too_many_source_stages")
    stages = []
    for path in entries:
        if path.suffix != ".json":
            continue
        stage, _ = record(path.relative_to(parent).as_posix(), 2 * 1024 * 1024, True)
        if stage.get("component") == "CNNFieldEncoder" and stage.get("node_id") == nodes[0]["node_id"]:
            stages.append(stage)
    if len(stages) != 1 or stages[0].get("status") != "succeeded":
        raise ValueError("source_completed_stage_missing_or_ambiguous")
    stage = stages[0]
    if (not isinstance(stage.get("execution_fingerprint"), str)
            or not re.fullmatch("[0-9a-f]{64}", stage["execution_fingerprint"])
            or stage.get("execution_runtime", {}).get("run_id") != source_id):
        raise ValueError("source_stage_identity_invalid")
    for name, path in (("checkpoint", "cnn/cnn_field.pt"), ("model", "onnx/blackbox_step.onnx")):
        if stage["artifacts"][name] != str(parent / path):
            raise ValueError("source_artifact_path_invalid")
        _, observed = record(path, 128 * 1024 * 1024)
        if stage["artifact_integrity"][name] != {"path": str(parent / path), **observed}:
            raise ValueError("source_file_digest_mismatch")
    return files
