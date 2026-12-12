"""Build a deterministic, reviewable DSNNML source release archive."""

import argparse
import hashlib
import json
import stat
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List

ROOT_FILES = (
    ".dockerignore",
    ".gitattributes",
    ".gitignore",
    "README.md",
    "项目说明与历史记录.md",
    "CONTEXT.md",
    "CODEX_RECONCILIATION.md",
    "EXTERNAL_INTEGRATION_TASKS.md",
    "pyproject.toml",
    "requirements-py38.txt",
    "requirements-cuda-py38.txt",
    "requirements.txt",
    "组件开发台账.md",
)
ROOT_DIRS = (
    "configs",
    "contracts",
    "deployment",
    "design",
    "dsnnml",
    "examples",
    "sample_data",
    "scripts",
    "tests",
)
# Only reviewed text, never recurse through local datasets or Run evidence.
BENCHMARK_FILES = (
    "benchmark/.gitignore",
    "benchmark/README.md",
    "benchmark/annulus-field/README.md",
    "benchmark/cifar100/README.md",
    "benchmark/etth1/README.md",
    "benchmark/pdebench-cnn/README.md",
    "benchmark/sac-linear/README.md",
    "benchmark/skab/README.md",
    "benchmark/swat-a1/README.md",
)
EXCLUDED_PARTS = {
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".git",
    ".venv",
    ".venv38",
    ".venv312",
    ".runtime312",
}
FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)


def _sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def collect_files(root: Path) -> List[Path]:
    root = validate_source_root(root)
    selected = []

    def visit(path):
        relative = path.relative_to(root)
        if EXCLUDED_PARTS.intersection(relative.parts):
            return  # Existing cache/environment exclusions are not release inputs.
        mode = _source_mode(path)
        if mode is None:
            return
        if sensitive(relative):
            raise ValueError("sensitive/runtime file in source allowlist: " + relative.as_posix())
        if stat.S_ISDIR(mode):
            for child in sorted(path.iterdir()):
                visit(child)
            return
        if not stat.S_ISREG(mode):
            raise ValueError("source input must be a regular file: " + relative.as_posix())
        if path.suffix in {".pyc", ".pyo"}:
            return
        selected.append(path)

    for name in ROOT_FILES + ROOT_DIRS:
        visit(root / name)
    for name in BENCHMARK_FILES:
        path = root / name
        # Validate ancestors from the outside in, before touching the child.
        for parent in reversed(Path(name).parents):
            if parent.parts:
                mode = _source_mode(root / parent)
                if mode is not None and not stat.S_ISDIR(mode):
                    raise ValueError("benchmark guide requires plain directories")
        mode = _source_mode(path)
        if mode is not None:
            if not stat.S_ISREG(mode):
                raise ValueError("benchmark guide must be a regular file: " + name)
            selected.append(path)
    return sorted(set(selected), key=lambda item: item.relative_to(root).as_posix())


def sensitive(path: Path) -> bool:
    """Shared offline/source policy; path screening is not content approval."""
    parts = [part.casefold() for part in path.parts]
    return (any(part in {"outputs", "jobs", "checkpoints", ".git", ".aws", ".ssh",
                        ".codex", ".agents", ".claude", "signing-key", "supervisor.sock"}
                or part.startswith(".maintainer-")
                or (part.startswith(".env") and part != ".env.example") for part in parts)
            or path.suffix.lower() in {".pem", ".key", ".p12", ".pfx", ".db", ".sqlite", ".sqlite3", ".pt", ".pth", ".log"})


def _source_mode(path: Path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
        raise ValueError("symlink/reparse point refused in source input: " + str(path))
    return info.st_mode


def validate_source_root(root: Path) -> Path:
    root = Path(root).absolute()
    for path in [root] + list(root.parents):
        mode = _source_mode(path)
        if mode is None or not stat.S_ISDIR(mode):
            raise ValueError("source root requires existing plain directories")
    return root


def _zip_info(name: str) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, FIXED_ZIP_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    return info


def validate_output_path(root: Path, output: Path) -> None:
    """Reject existing and future outputs inside the source input selection."""
    root = root.resolve()
    output = output.resolve()
    # Reject future input paths too, not just already-existing collected files.
    # Otherwise the first build silently adds its own archive to the source tree.
    if (output in {root / name for name in ROOT_FILES + BENCHMARK_FILES}
            or any(output == root / name or root / name in output.parents for name in ROOT_DIRS)):
        raise ValueError("output archive must be outside release input paths")


def _validate_reference_catalog(payloads) -> None:
    """Bind offline reference hashes to the exact bytes about to be archived.

    This is an identity guard, not runtime/schema or release approval. Minimal
    source fixtures without the optional reference page remain supported.
    """
    sources = dict(payloads)
    raw = sources.get("design/prototype/component-catalog.js")
    if raw is None:
        return
    try:
        value = json.loads(raw.decode("utf-8").split("const catalog = ", 1)[1]
                           .split("; if(typeof module", 1)[0])
        items = value["items"]
        if not isinstance(items, list) or not items:
            raise ValueError("empty reference catalog")
        references = [(value["source"], value["source_sha256"])]
        references.extend((item["source_path"], item["source_sha256"]) for item in items)
        for name, expected in references:
            if (not isinstance(name, str) or not name.startswith("dsnnml/")
                    or name not in sources or not isinstance(expected, str)
                    or hashlib.sha256(sources[name]).hexdigest() != expected):
                raise ValueError("reference catalog source identity differs")
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise ValueError(
            "reference catalog does not match release source bytes; "
            "regenerate and review before building") from error


def build_bundle(root: Path, output: Path) -> Dict[str, object]:
    root = validate_source_root(root)
    output = output.resolve()
    validate_output_path(root, output)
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

    _validate_reference_catalog(payloads)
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
