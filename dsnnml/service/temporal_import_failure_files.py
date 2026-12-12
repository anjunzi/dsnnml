"""Bounded owner-side failure snapshots; neither models nor retry authority."""

import hashlib
import os
import re
from pathlib import Path

from dsnnml.service.s3_temporal_pod_recovery import _bytes

CONTRACT = "temporal-import-failure-files-v1"


def validate(snapshot):
    from dsnnml.training.temporal_field_artifact import MAX_ARTIFACT_BYTES

    if (type(snapshot) is not dict or set(snapshot) != {"contract", "copy", "stage"}
            or snapshot["contract"] != CONTRACT):
        raise ValueError("temporal import failure snapshot missing or invalid")
    for key, limit, pattern in (
        ("copy", MAX_ARTIFACT_BYTES, r"checkpoint\.pt|\.checkpoint\.pt\.[0-9a-f]{32}\.tmp"),
        ("stage", 1024 * 1024, r"[0-9a-f]{20}\.json|\.[0-9a-f]{20}\.json\.[0-9a-f]{32}\.tmp"),
    ):
        item = snapshot[key]
        if item is None:
            continue
        if (type(item) is not dict or set(item) != {"name", "sha256", "size_bytes"}
                or type(item["name"]) is not str or re.fullmatch(pattern, item["name"]) is None
                or type(item["sha256"]) is not str or re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) is None
                or type(item["size_bytes"]) is not int or not 0 <= item["size_bytes"] <= limit):
            raise ValueError("temporal import failure snapshot file invalid")
        if item["size_bytes"] == 0 and not (
                (re.fullmatch(r"\.[0-9a-f]{20}\.json\.[0-9a-f]{32}\.tmp", item["name"])
                 or re.fullmatch(r"\.checkpoint\.pt\.[0-9a-f]{32}\.tmp", item["name"]))
                and item["sha256"] == hashlib.sha256(b"").hexdigest()):
            raise ValueError("only owned temporary files may have empty failure evidence")
    if snapshot["stage"] is not None and (
            snapshot["copy"] is None or snapshot["copy"]["name"] != "checkpoint.pt"):
        raise ValueError("temporal import stage cannot precede the complete copy")


def completed_copy_fields(snapshot):
    """Only the already-qualified complete-copy/uncommitted-stage window."""
    validate(snapshot)
    copied = snapshot["copy"]
    if copied is None or copied["name"] != "checkpoint.pt":
        raise ValueError("temporal partial-copy recovery is not yet qualified")
    if snapshot["stage"] is not None and not snapshot["stage"]["name"].endswith(".tmp"):
        raise ValueError("temporal committed stage requires its distinct import observation")
    return {"partial_basis": {key: copied[key] for key in ("sha256", "size_bytes")},
            "temporary_manifest": snapshot["stage"]}


def capture(order, jobs_dir, run_id):
    """Read at most one copied file and one owned stage, no deserialization.

    Called by the enrolled owner after failed I/O, outside the Run transaction.
    The owner must validate itself again before committing this observation.
    Unknown paths/progress are rejected, not guessed or deleted.
    """
    from dsnnml.service.s3_temporal_recovery import context_for
    from dsnnml.service.temporal_pretraining_observation import _empty_owned
    from dsnnml.training.temporal_field_artifact import MAX_ARTIFACT_BYTES

    root = Path(jobs_dir) / run_id
    if root.is_symlink() or root.resolve(strict=True) != root.absolute():
        raise ValueError("temporal import failure workspace redirected")
    context = context_for(order, jobs_dir, run_id)
    stem = hashlib.sha256(f"{context.stage_id}\0{context.node_id}".encode()).hexdigest()[:20]

    def names(path):
        if path.is_symlink() or path.resolve(strict=True) != path.absolute():
            raise ValueError("temporal import failure path redirected")
        with os.scandir(path) as entries:
            first, second = next(entries, None), next(entries, None)
            if second is not None:
                raise ValueError("temporal import failure has unexplained files")
            return [] if first is None else [first.name]

    def file_fact(folder, present, limit, allow_empty_copy=False, allow_empty_stage=False):
        if not present:
            return None
        path = folder / present[0]
        if path.is_symlink() or path.resolve(strict=True) != path.absolute() or not path.is_file():
            raise ValueError("temporal import failure file redirected or not regular")
        if ((allow_empty_stage or (allow_empty_copy
                and re.fullmatch(r"\.checkpoint\.pt\.[0-9a-f]{32}\.tmp", present[0])))
                and path.stat().st_size == 0):
            # This is retained failure evidence, never a model to deserialize.
            with path.open("rb") as stream:
                body = stream.read(1)
            if body:
                raise ValueError("temporal import empty temporary file changed while reading")
        else:
            body = _bytes(path, limit)
        return {"name": present[0], "sha256": hashlib.sha256(body).hexdigest(), "size_bytes": len(body)}

    restored, stages = root / "restored", root / "stages"
    if names(restored) != [stem]:
        raise ValueError("temporal import failure has no owned copy directory")
    copied_names, stage_names = names(restored / stem), names(stages)
    if copied_names and re.fullmatch(
            r"checkpoint\.pt|\.checkpoint\.pt\.[0-9a-f]{32}\.tmp", copied_names[0]) is None:
        raise ValueError("temporal import failure copy name invalid")
    if stage_names and re.fullmatch(stem + r"\.json|\." + stem + r"\.json\.[0-9a-f]{32}\.tmp", stage_names[0]) is None:
        raise ValueError("temporal import failure contains unexplained stage progress")
    result = {"contract": CONTRACT,
              "copy": file_fact(restored / stem, copied_names, MAX_ARTIFACT_BYTES, allow_empty_copy=True),
              "stage": file_fact(stages, stage_names, 1024 * 1024,
                                 allow_empty_stage=bool(stage_names and stage_names[0].endswith(".tmp")))}
    validate(result)
    _empty_owned(root / "checkpoints/in_progress")
    _empty_owned(root / "onnx")
    if (root / "card.json").exists() or (root / "card.json").is_symlink():
        raise ValueError("temporal import failure contains unexplained delivery progress")
    for node in order["recipe_snapshot"]["nodes"]:
        _empty_owned(root / "temporal" / hashlib.sha256(node["node_id"].encode()).hexdigest()[:24])
    if (names(restored) != [stem] or names(restored / stem) != copied_names
            or names(stages) != stage_names):
        raise ValueError("temporal import failure paths changed while reading")
    return result
