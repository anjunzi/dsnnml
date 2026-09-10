"""Explicit same-host FMU lineage contract, never a global model cache."""

import hashlib
import json
import platform
import sys
from importlib import metadata
from pathlib import Path

COMPONENTS = {"CNNFieldEncoder", "JointTemporalField", "SACAgent"}


def environment_identity():
    from dsnnml import __version__

    versions = {}
    for name in ("pythonfmu", "fmpy", "numpy", "onnxruntime", "torch", "lxml"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "unavailable"
    return {"contract": "stateless-fmi2-lineage-v1", "service_version": __version__,
            "python": sys.version, "platform": sys.platform, "machine": platform.machine(),
            "dependencies": versions,
            "template_sha256": hashlib.sha256(Path(__file__).with_name("stateless_template.txt").read_bytes()).hexdigest()}


def descriptor(context, report):
    return {"schema_version": "1.0", "component": context.component,
            "execution_fingerprint": context.execution_fingerprint,
            "environment": environment_identity(), "fmu_sha256": report["sha256"],
            "model_sha256": report["interface"]["model_sha256"]}


def supports(context, result):
    if (context.component not in COMPONENTS or context.runtime is None
            or context.runtime.metadata.get("requested_delivery_format") != "fmu"):
        return False
    state = result.outputs.get("fmu_reuse")
    report = result.outputs.get("summary", {}).get("fmu_package")
    integrity = (result.restored_manifest or {}).get("artifact_integrity", {})
    if not isinstance(state, dict) or not isinstance(report, dict):
        return False
    if not {"model", "base_card", "checkpoint", "fmu"} <= set(result.artifacts):
        return False
    expected = {"schema_version": "1.0", "component": context.component,
                "execution_fingerprint": context.execution_fingerprint, "environment": environment_identity(),
                "fmu_sha256": integrity.get("fmu", {}).get("sha256"),
                "model_sha256": integrity.get("model", {}).get("sha256")}
    return (state == expected and report.get("native_load_and_steps") == "passed"
            and report.get("sha256") == state["fmu_sha256"]
            and report.get("interface", {}).get("model_sha256") == state["model_sha256"])


def rebind_imported_card(path, replacements, run_id, root, rewrite):
    """Rebind only operational paths/identity; retain training and assessment history."""
    card = rewrite(json.loads(path.read_text(encoding="utf-8")), replacements)
    card["job_id"] = card["subject_id"] = run_id
    if "event_log" in card.get("artifacts", {}):
        card["artifacts"]["event_log"] = str(root / "events.jsonl")
    path.write_text(json.dumps(card, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
