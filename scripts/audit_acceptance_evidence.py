"""Read-only acceptance index; missing evidence is not a failed test."""

import argparse
import hashlib
import json
from pathlib import Path

LEDGERS = (
    "安装态异常检测验收台账.json",
    "安装态推理验收台账.json",
    "安装态控制服务验收台账.json",
    "安装态组合工具验收映射.json",
    "安装态独立模型工具验收映射.json",
    "安装态训练专项验收映射.json",
    "交付工具验收台账.json",
)


def reconcile(sources, ledgers):
    """Match exact file identities, retaining original selection and limitations."""
    references = {}
    for name, ledger in ledgers.items():
        groups = [(ledger, ledger.get("files", []))]
        groups.extend((mode, mode.get("files", [])) for mode in ledger.get("modes", []))
        for group, files in groups:
            for item in files:
                path = item["path"]
                ref = {"ledger": name, "record": item, "context": {
                    key: value for key, value in group.items() if key != "files"
                }}
                ref["ledger_limitations"] = ledger.get("limitations", [])
                references.setdefault(path, []).append(ref)
    files = []
    for path, digest in sorted(sources.items()):
        refs = references.pop(path, [])
        for ref in refs:
            ref["matches_current_file"] = ref["record"].get("sha256") == digest
        status = "not_indexed"
        if refs:
            status = "indexed_current" if all(
                ref["matches_current_file"] for ref in refs
            ) else "stale_or_conflicting_index"
        files.append({"path": path, "sha256": digest, "status": status,
                      "references": refs})
    counts = {status: sum(item["status"] == status for item in files) for status in (
        "indexed_current", "stale_or_conflicting_index", "not_indexed"
    )}
    return {
        "schema_version": 1, "execution_performed": False,
        "limitations": [
            "Index matches are not new execution, code coverage, or release approval.",
            "Current means test file bytes only; fixtures/tools/dependencies need separate checks.",
            "Original partial selections, exclusions and mock boundaries still apply.",
            "Not indexed may have other evidence; do not automatically rerun or label failed.",
            "Only named JSON ledgers are read; prose and non-pytest scenarios are not inferred.",
        ],
        "counts": counts, "files": files,
        "references_without_current_test_file": references,
    }


def audit(root):
    root = Path(root).resolve()
    tests = root / "tests"
    if not tests.is_dir():
        raise ValueError("tests directory is missing")
    sources = {}
    for path in sorted(tests.rglob("test_*.py")):
        if path.is_symlink() or root not in path.resolve().parents:
            raise ValueError("test source must be an owned regular file")
        sources[path.relative_to(root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    ledgers = {}
    ledger_hashes = {}
    for name in LEDGERS:
        path = root / "design" / name
        if path.is_symlink() or root not in path.resolve().parents:
            raise ValueError("ledger must be an owned regular file")
        raw = path.read_bytes()
        ledgers[name] = json.loads(raw.decode("utf-8-sig"))
        ledger_hashes[name] = hashlib.sha256(raw).hexdigest()
    report = reconcile(sources, ledgers)
    report["ledger_sha256"] = ledger_hashes
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(audit(args.root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
