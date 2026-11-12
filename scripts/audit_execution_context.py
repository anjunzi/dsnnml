"""Capture local verification inputs; never infer provenance of earlier reports."""

import argparse
import hashlib
import json
import platform
import re
import sys
from importlib import metadata
from pathlib import Path

INPUT_DIRS = ("dsnnml", "scripts", "tests", "contracts", "configs")
EXCLUDED = {"__pycache__", ".pytest_cache", ".ruff_cache"}


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _entry(path, name):
    raw = path.read_bytes()
    return {"path": name, "size": len(raw), "sha256": _hash(raw)}


def snapshot(source, evidence=()):
    """Inventory current inputs/environment, not a dependency lock or attestation."""
    source = Path(source).resolve()
    if not (source / "pyproject.toml").is_file():
        raise ValueError("source requires pyproject.toml")
    paths = [source / "pyproject.toml"]
    paths.extend(source.glob("requirements*.txt"))
    for name in INPUT_DIRS:
        directory = source / name
        if not directory.is_dir():
            raise ValueError("missing verification input directory: " + name)
        paths.extend(directory.rglob("*"))
    entries = []
    for path in sorted(set(paths)):
        relative = path.relative_to(source)
        if EXCLUDED.intersection(relative.parts) or path.suffix in {".pyc", ".pyo"}:
            continue
        if path.is_symlink() or source not in path.resolve().parents:
            raise ValueError("verification input is linked or outside source: " + str(path))
        if path.is_file():
            entries.append(_entry(path, relative.as_posix()))
    distributions = []
    for dist in metadata.distributions():
        name = dist.metadata.get("Name")
        if not name or not dist.version:
            raise ValueError("distribution metadata lacks name/version")
        distributions.append({"name": re.sub(r"[-_.]+", "-", name).lower(),
                              "version": dist.version})
    distributions.sort(key=lambda item: (item["name"], item["version"]))
    environment = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "system": platform.system(),
        "machine": platform.machine(),
        "executable": sys.executable,
        "distributions": distributions,
    }
    observations = []
    for value in evidence:
        path = Path(value)
        if path.is_symlink() or not path.is_file():
            raise ValueError("evidence must be an existing regular file")
        observations.append(_entry(path, str(path.resolve())))
    identity = {"inputs": entries, "environment": environment}
    return {
        "schema_version": 1,
        "artifact_kind": "dsnnml_verification_context",
        "context_sha256": _hash(json.dumps(
            identity, sort_keys=True, separators=(",", ":")).encode("utf-8")),
        **identity,
        "observed_evidence": observations,
        "historical_evidence_execution_bound": False,
        "limitations": [
            "Inventory is not an installable dependency lock or dependency byte verification.",
            "Observed reports are hashed only; their execution identity is not inferred.",
            "Before/after equality cannot rule out transient concurrent modifications.",
            "No training, dependency installation, test execution or release approval.",
        ],
    }


def require_unchanged(before, after):
    if before["context_sha256"] != after["context_sha256"]:
        raise ValueError("verification inputs or environment changed during execution")


def write_report(path, report):
    """Create new evidence only; never replace an earlier report."""
    raw = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(raw)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, action="append", default=[])
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    report = snapshot(args.source, args.evidence)
    write_report(args.report, report)
    print(json.dumps({"report": str(args.report), "context_sha256": report["context_sha256"],
                      "input_count": len(report["inputs"]),
                      "distribution_count": len(report["environment"]["distributions"]),
                      "historical_evidence_execution_bound": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
