"""Shared read-only Run lineage checks for CNN and Transformer search."""

import json
import re
from copy import deepcopy
from pathlib import Path

from dsnnml.service.cnn_search_exit_evidence import _object, _read


def inspect_search_run_lineage(repository, jobs_root, child_id, *, component, source_only=False, root_execution=False,
                               allow_canceling=False):
    """Bracket a bounded Run chain read; never reserve, enqueue or load models.

    The returned recheck must be called at import/publication safe points by a
    future production adapter. Terminal status alone is not worker-exit proof.
    """
    if component not in {"CNNFieldEncoder", "TransformerAnomalyDetector"}:
        raise ValueError("unsupported search lineage component")
    if root_execution and (source_only or component != "TransformerAnomalyDetector"):
        raise ValueError("invalid root search authority mode")
    if allow_canceling and (source_only or component != "TransformerAnomalyDetector"):
        raise ValueError("canceling authority is only for Transformer execution settlement")
    jobs_root = Path(jobs_root).absolute()
    def observe():
        records, current, seen = [], child_id, set()
        while current:
            if (not isinstance(current, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", current)
                    or current in seen or len(records) >= (32 if source_only else 33)):
                raise ValueError("invalid or cyclic search Run lineage")
            seen.add(current)
            record = deepcopy(repository.get_run_with_order(current))
            if not isinstance(record, dict) or not isinstance(record.get("run"), dict) or not isinstance(record.get("order"), dict):
                raise ValueError("search Run authority missing")
            run, order = record["run"], record["order"]
            status = "running" if not records and not source_only else "failed"
            if allow_canceling and not records and run.get("status") == "canceling":
                status = "canceling"
            if (run.get("job_id") != current or run.get("status") != status or run.get("device") != "cpu"
                    or not order.get("order_id") or run.get("order_id") != order["order_id"]
                    or run.get("internal_execution_contract") or order.get("requested_delivery_format") != "onnx"
                    or run.get("delivery_options") != order.get("delivery_options", {})
                    or type(run.get("attempt")) is not int or run["attempt"] < 1):
                raise ValueError("search recovery requires ordinary CPU/ONNX running child and failed ancestors")
            nodes = order.get("recipe_snapshot", {}).get("nodes", [])
            if (not isinstance(nodes, list) or len(nodes) != 1 or nodes[0].get("component") != component
                    or not isinstance(nodes[0].get("parameters", {}).get("hpo"), dict)):
                raise ValueError("search authority requires standalone declared HPO component")
            root = jobs_root / current
            if root.resolve(strict=True) != root:
                raise ValueError("redirected search Run workspace")
            saved_order = json.loads(_read(root / "order.json", 8 * 1024 * 1024), object_pairs_hook=_object)
            saved_run = json.loads(_read(root / "status.json", 8 * 1024 * 1024), object_pairs_hook=_object)
            keys = ("job_id", "order_id", "status", "device", "source_job_id", "root_job_id", "attempt",
                    "delivery_options", "internal_execution_contract")
            if saved_order != order or any(saved_run.get(key) != run.get(key) for key in keys):
                raise ValueError("search disk snapshot differs from Run authority")
            if records:
                child = records[-1]
                if (child["order"] != order or child["run"].get("root_job_id") != run.get("root_job_id")
                        or child["run"]["attempt"] != run["attempt"] + 1):
                    raise ValueError("search retry order/root/attempt mismatch")
            records.append(record)
            current = run.get("source_job_id") or ""
            if not current and (run["attempt"] != 1 or run.get("root_job_id") != run["job_id"]):
                raise ValueError("search lineage root is inconsistent")
        if root_execution and (len(records) != 1 or records[0]["run"].get("source_job_id")):
            raise ValueError("root search execution cannot inherit a source")
        if len(records) < (1 if source_only or root_execution else 2):
            raise ValueError("search recovery child has no direct source")
        return records
    initial = observe()
    def recheck():
        if observe() != initial:
            raise ValueError("search Run authority changed during observation")
    recheck()
    return {"records": deepcopy(initial), "recheck": recheck, "resume_authorized": False,
            "pending_checks": ["execution_context", "stopped_workers", "source_journals", "checkpoint_payload"]}
