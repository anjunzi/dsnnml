"""Bounded declared sample/group separation; not real-world provenance proof."""

import hashlib
import json

SPLITS = ("train", "validation", "test")
MAX_ROWS = 10000


def sample_manifest(value, counts=None):
    meta = value.metadata if hasattr(value, "metadata") else value.get("metadata", {})
    if "sample_provenance" not in meta:
        return None
    manifest = meta["sample_provenance"]
    if (not isinstance(manifest, dict) or set(manifest) != {"contract_id", "namespace", "splits"}
            or manifest["contract_id"] != "cnn-sample-provenance-v1"):
        raise ValueError("invalid CNN sample provenance contract")
    def text(value):
        return isinstance(value, str) and 0 < len(value) <= 128 and value == value.strip()
    if not text(manifest["namespace"]) or not isinstance(manifest["splits"], dict) or set(manifest["splits"]) != set(SPLITS):
        raise ValueError("sample provenance needs one namespace and three splits")
    total = 0
    seen_ids, seen_groups = set(), set()
    for split in SPLITS:
        rows = manifest["splits"][split]
        if not isinstance(rows, dict) or set(rows) != {"sample_ids", "group_ids"}:
            raise ValueError("each split requires ordered sample_ids and group_ids")
        ids, groups = rows["sample_ids"], rows["group_ids"]
        if (not isinstance(ids, list) or not isinstance(groups, list) or not ids or len(ids) != len(groups)
                or len(ids) > MAX_ROWS or any(not text(v) for v in ids + groups)):
            raise ValueError("invalid sample/group IDs or row budget")
        total += len(ids)
        if total > MAX_ROWS or len(set(ids)) != len(ids):
            raise ValueError("duplicate samples or manifest row budget exceeded")
        if counts is not None and len(ids) != counts[split]:
            raise ValueError("sample manifest does not match actual array rows")
        if seen_ids.intersection(ids) or seen_groups.intersection(groups):
            raise ValueError("sample or source group leaks across dataset splits")
        seen_ids.update(ids)
        seen_groups.update(groups)
    return manifest


def check_candidate_samples(assessment, training=None):
    """Pair test groups are disjoint; neither may occur in candidate dataset splits."""
    refs = dict(assessment)
    if training is not None:
        refs["candidate_data"] = training
    manifests = {role: sample_manifest(value) for role, value in refs.items()}
    result = {"contract": "cnn-sample-separation-evidence-v1", "status": "not_provided",
        "scope": "declared_sample_and_group_ids_only",
        "source_independence_verified": False, "parent_training_overlap_checked": False,
        "candidate_training_overlap_checked": False, "manifest_sha256": {}}
    if all(value is None for value in manifests.values()):
        return result
    if any(value is None for value in manifests.values()):
        raise ValueError("sample provenance must be provided for every assessment and candidate role")
    if len({value["namespace"] for value in manifests.values()}) != 1:
        raise ValueError("sample provenance namespaces must match; remapping is not inferred")
    seen_ids, seen_groups = set(), set()
    for role, manifest in manifests.items():
        splits = SPLITS if role == "candidate_data" else ("test",)
        ids = {v for split in splits for v in manifest["splits"][split]["sample_ids"]}
        groups = {v for split in splits for v in manifest["splits"][split]["group_ids"]}
        if seen_ids & ids or seen_groups & groups:
            raise ValueError("candidate/assessment samples or source groups overlap")
        seen_ids.update(ids)
        seen_groups.update(groups)
        result["manifest_sha256"][role] = hashlib.sha256(json.dumps(manifest, sort_keys=True,
            ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    result.update(status="declared_ids_disjoint", candidate_training_overlap_checked=training is not None)
    return result


def validate_dataset_rows(artifact, data):
    return sample_manifest(artifact, {split: len(getattr(data, split + "_grids")) for split in SPLITS})
