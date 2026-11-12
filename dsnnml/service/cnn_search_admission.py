"""Read-only HPO retry file admission; never load tensors or start a worker."""

import json
import re
from pathlib import Path

from dsnnml.service.cnn_search_exit_authority import inspect_hpo_recovery_files
from dsnnml.service.cnn_search_exit_evidence import JOURNAL_LIMIT, _object, _read


def inspect_hpo_retry(repository, jobs_root, job_id, order):
    """Require supervisor evidence before enqueue, including terminal journals.

    A file pass does not establish numerical eligibility. The executing node
    independently repeats authority/file checks and validates numerical state.
    """
    nodes = (order or {}).get("recipe_snapshot", {}).get("nodes", [])
    if (len(nodes) != 1 or nodes[0].get("component") != "CNNFieldEncoder"
            or not isinstance(nodes[0].get("parameters", {}).get("hpo"), dict)):
        return None
    root = Path(jobs_root).absolute() / job_id / "hpo"
    if root.resolve(strict=True) != root:
        raise ValueError("redirected HPO recovery directory")
    attempts = []
    for path in root.iterdir():
        attempts.append(path)
        if len(attempts) > 1:
            raise ValueError("ambiguous HPO recovery attempts")
    if len(attempts) != 1 or not re.fullmatch(r"[0-9a-f]{32}", attempts[0].name):
        raise ValueError("missing owned HPO recovery attempt")
    raw = _read(attempts[0] / "search-state.json", JOURNAL_LIMIT)
    state = json.loads(raw, object_pairs_hook=_object)
    if (not isinstance(state, dict) or state.get("schema_version") != "1.2"
            or state.get("kind") != "cnn_search_progress" or state.get("run_id") != job_id
            or state.get("recovery_ready") is not True):
        raise ValueError("HPO recovery requires its trusted source budget journal")
    # A receipt must never be bypassed by rewriting the sealed phase.
    has_receipt = (attempts[0] / "supervised-exit.json").exists()
    if state.get("phase") in {"failed", "canceled", "completed"} and not has_receipt:
        raise ValueError("terminal HPO journal is not a supervisor stop receipt")
    evidence = inspect_hpo_recovery_files(repository, jobs_root, job_id)
    if _read(attempts[0] / "search-state.json", JOURNAL_LIMIT) != raw:
        raise ValueError("HPO recovery journal changed during admission")
    return evidence
