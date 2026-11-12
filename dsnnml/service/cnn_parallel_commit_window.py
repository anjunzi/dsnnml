"""Bounded observations for a stopped parallel worker's unacknowledged save.

Must be sealed by the owning supervisor before use. This function neither
proves process exit nor grants recovery, and never rewrites the parent journal.
"""

import hashlib
import json
from pathlib import Path

from dsnnml.domain.cnn_search import plan_cnn_search
from dsnnml.service.cnn_search_evidence import MAX_MANIFEST_BYTES, checkpoint_snapshot
from dsnnml.service.cnn_search_exit_evidence import _object, _read

MAX_TOTAL_BYTES = 512 * 1024 * 1024


def observe_parallel_commit_window(attempt, context, state):
    candidates = plan_cnn_search(context.parameters)
    if (len(candidates) > 16 or state.get("run_id") != context.runtime.run_id
            or state.get("node_id") != context.node_id or state.get("parameters") != context.parameters
            or state.get("execution_fingerprint") != context.execution_fingerprint
            or not isinstance(state.get("candidates"), list) or len(state["candidates"]) != len(candidates)):
        raise ValueError("parallel commit-window identity differs")
    attempt = Path(attempt).absolute()
    stem = hashlib.sha256((context.component + "\0" + context.node_id).encode()).hexdigest()[:20]
    observed, remaining = [], MAX_TOTAL_BYTES
    for index, (parameters, item) in enumerate(zip(candidates, state["candidates"]), 1):
        fingerprint = hashlib.sha256(json.dumps({"contract": "cnn-search-v1", "parent": context.execution_fingerprint,
            "parameters": parameters, "trial": index - 1}, sort_keys=True).encode()).hexdigest()
        if (item.get("trial") != index or type(item.get("trial")) is not int or item.get("parameters") != parameters
                or item.get("execution_fingerprint") != fingerprint
                or item.get("status") not in {"pending", "reserved", "completed"}):
            raise ValueError("parallel commit-window candidate differs")
        directory = attempt / f"trial-{index:03d}/checkpoints/in_progress"
        pointer_path = directory / (stem + "-resume.json")
        if directory.exists():
            if directory.resolve(strict=True) != directory:
                raise ValueError("parallel commit-window directory redirected")
            for count, path in enumerate(directory.iterdir(), 1):
                if count > 128 or (path.name.endswith("-resume.json") and path.name != pointer_path.name):
                    raise ValueError("parallel commit-window unexpected pointer or entry count")
        previous = item.get("checkpoint_pointer")
        if not pointer_path.exists():
            if previous is not None or item["status"] == "completed":
                raise ValueError("parallel committed pointer disappeared")
            continue
        if item["status"] == "pending":
            raise ValueError("parallel unreserved candidate has a checkpoint")
        manifest_bytes = _read(pointer_path, MAX_MANIFEST_BYTES)
        manifest = json.loads(manifest_bytes, object_pairs_hook=_object)
        size = manifest.get("size_bytes") if isinstance(manifest, dict) else None
        if type(size) is not int or not 0 < size <= remaining:
            raise ValueError("parallel commit-window aggregate byte limit")
        remaining -= size
        snapshot = checkpoint_snapshot(attempt, index, context.component, context.node_id, parameters.get("epochs", 20),
            expected=previous if item["status"] == "completed" else None,
            require_completed=item["status"] == "completed")
        if snapshot["sha256"] != hashlib.sha256(manifest_bytes).hexdigest():
            raise ValueError("parallel commit-window changed during observation")
        if snapshot["manifest"]["execution_fingerprint"] != fingerprint:
            raise ValueError("parallel commit-window checkpoint identity differs")
        if previous is not None:
            old = previous["manifest"]
            new = snapshot["manifest"]
            before = (old["completed_epoch"], old.get("completed_batches", 0))
            after = (new["completed_epoch"], new.get("completed_batches", 0))
            if after < before or (after == before and snapshot != previous):
                raise ValueError("parallel commit-window regressed or replaced the same progress")
        if item["status"] == "reserved" and snapshot != previous:
            observed.append({"trial": index, "checkpoint_pointer": snapshot})
    return {"observations": observed, "checkpoint_bytes": MAX_TOTAL_BYTES - remaining,
            "recovery_authorized": False}
