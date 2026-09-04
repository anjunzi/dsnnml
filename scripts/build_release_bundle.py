"""Build a deterministic, reviewable DSNNML source release archive."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List

ROOT_FILES = (
    ".dockerignore",
    ".gitignore",
    "README.md",
    "pyproject.toml",
    "requirements-py38.txt",
    "requirements.txt",
    "组件开发台账.md",
)
ROOT_DIRS = (
    "configs",
    "contracts",
    "deployment",
    "design",
    "dsnnml",
    "sample_data",
    "scripts",
    "tests",
)
EXCLUDED_PARTS = {
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".git",
    ".venv",
    ".venv38",
}
FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)


def _sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def collect_files(root: Path) -> List[Path]:
    files = [root / name for name in ROOT_FILES]
    for directory in ROOT_DIRS:
        files.extend(path for path in (root / directory).rglob("*") if path.is_file())
    selected = []
    for path in files:
        relative = path.relative_to(root)
        if not path.is_file() or EXCLUDED_PARTS.intersection(relative.parts):
            continue
        if path.suffix in {".pyc", ".pyo"}:
            continue
        selected.append(path)
    return sorted(set(selected), key=lambda item: item.relative_to(root).as_posix())


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, FIXED_ZIP_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    return info


def build_bundle(root: Path, output: Path) -> Dict[str, object]:
    root = root.resolve()
    output = output.resolve()
    files = collect_files(root)
    if output in files:
        raise ValueError("output archive must not be part of the release input")

    entries = []
    payloads = []
    for path in files:
        relative = path.relative_to(root).as_posix()
        data = path.read_bytes()
        payloads.append((relative, data))
        entries.append({"path": relative, "size": len(data), "sha256": _sha256(data)})

    manifest = {
        "schema_version": "1.0",
        "artifact_kind": "dsnnml_source_release",
        "file_count": len(entries),
        "files": entries,
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", allowZip64=True) as archive:
        for relative, data in payloads:
            archive.writestr(_zip_info(relative), data)
        archive.writestr(_zip_info("RELEASE-MANIFEST.json"), manifest_bytes)

    archive_bytes = output.read_bytes()
    return {
        "archive": str(output),
        "size": len(archive_bytes),
        "sha256": _sha256(archive_bytes),
        "file_count": len(entries),
        "manifest_sha256": _sha256(manifest_bytes),
    }


def main(argv: Iterable[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(build_bundle(args.root, args.output), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
