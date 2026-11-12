"""Read-only test inventory; lexical hints are NOT an execution safety gate."""

import argparse
import ast
import hashlib
import json
from pathlib import Path

HINTS = {
    "training": ("fit", "train", "optimizer"),
    "device": ("cuda", "gpu", "mps"),
    "process": ("subprocess", "spawn", "terminate", "process"),
    "network_or_deployment": ("requests", "urlopen", "docker", "download", "socket"),
    "filesystem_mutation": ("write_", "unlink", "rmtree", "rename", "mkdir"),
}


def inventory(root):
    """Parse source without importing it; report unresolved scope explicitly."""
    root = Path(root).resolve()
    directory = root / "tests"
    if not directory.is_dir():
        raise ValueError("tests directory is missing")
    records = []
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("test_*.py")):
        if path.is_symlink() or root not in path.resolve().parents:
            raise ValueError("test source must be an owned regular file")
        raw = path.read_bytes()
        relative = path.relative_to(root).as_posix()
        sha = hashlib.sha256(raw).hexdigest()
        digest.update((relative + "\0" + sha + "\n").encode("utf-8"))
        record = {"path": relative, "sha256": sha, "review_status": "unreviewed"}
        try:
            tree = ast.parse(raw, filename=relative)
        except (SyntaxError, ValueError) as exc:
            record["parse_error"] = type(exc).__name__
            records.append(record)
            continue
        nodes = list(ast.walk(tree))
        record["test_function_definitions"] = sum(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name.startswith("test_") for node in nodes
        )
        imports = set()
        for node in nodes:
            if isinstance(node, ast.Import):
                imports.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = "." * node.level + (node.module or "")
                imports.add(module)
                imports.update(module + "." + alias.name for alias in node.names)
        record["test_helper_imports"] = sorted(
            name for name in imports if name.startswith("tests.") or name.startswith(".")
        )
        source = raw.decode("utf-8-sig").lower()
        record["review_hints"] = [
            name for name, terms in HINTS.items() if any(term in source for term in terms)
        ]
        records.append(record)
    return {
        "schema_version": "1.0",
        "scope": "tests/**/test_*.py only; not a full source or dependency freeze",
        "execution_performed": False,
        "safety_approved": False,
        "limitations": [
            "Hints include comments and mocks; absence does not prove safety.",
            "Imported helpers, fixtures, collection hooks and dynamic imports require review.",
            "Definition counts are not collected pytest cases or pass counts.",
            "JavaScript tests and non-test-named helpers are outside this digest.",
        ],
        "test_file_count": len(records),
        "test_sources_sha256": digest.hexdigest(),
        "files": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(inventory(args.root), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
