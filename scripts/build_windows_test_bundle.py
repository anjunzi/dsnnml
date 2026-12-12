"""Build a self-contained Windows 10 Docker Desktop test deployment archive."""

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.build_release_bundle import (
    FIXED_ZIP_TIME,
    collect_files,
    validate_output_path,
    validate_source_root,
)


def _sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _zip_info(name: str, *, compress_type: int) -> zipfile.ZipInfo:
    info = zipfile.ZipInfo(name, FIXED_ZIP_TIME)
    info.compress_type = compress_type
    info.external_attr = 0o100644 << 16
    return info


def _wheelhouse_files(wheelhouse: Path) -> List[Path]:
    files = sorted(
        (path for path in wheelhouse.iterdir() if path.is_file()),
        key=lambda path: path.name,
    )
    wheels = [path for path in files if path.suffix == ".whl"]
    if len(wheels) != 47:
        raise ValueError(f"Windows test bundle requires exactly 47 wheels, found {len(wheels)}")
    if not (wheelhouse / "wheelhouse-manifest.json").is_file():
        raise FileNotFoundError("wheelhouse-manifest.json is missing")
    return files


def build_windows_bundle(
    root: Path, wheelhouse: Path, base_image_archive: Path, output: Path
) -> Dict[str, object]:
    root = validate_source_root(root)
    wheelhouse = wheelhouse.resolve()
    base_image_archive = base_image_archive.resolve()
    output = output.resolve()
    validate_output_path(root, output)
    if output == wheelhouse or wheelhouse in output.parents:
        raise ValueError("output archive must be outside wheelhouse input paths")
    if output == base_image_archive:
        raise ValueError("output archive must not overwrite the base-image input")
    payloads: List[Tuple[str, bytes, int]] = []

    if not base_image_archive.is_file():
        raise FileNotFoundError(f"base-image archive is missing: {base_image_archive}")

    for source in collect_files(root):
        relative = source.relative_to(root).as_posix()
        payloads.append((f"source/{relative}", source.read_bytes(), zipfile.ZIP_DEFLATED))

    for source in _wheelhouse_files(wheelhouse):
        payloads.append((f"wheelhouse/{source.name}", source.read_bytes(), zipfile.ZIP_STORED))

    payloads.append(
        (
            "images/python-3.8.20-slim-bookworm-linux-amd64.tar",
            base_image_archive.read_bytes(),
            zipfile.ZIP_STORED,
        )
    )

    for source_name, archive_name in (
        ("deployment/windows/Deploy-Windows10.ps1", "Deploy-Windows10.ps1"),
        ("deployment/windows/README.md", "README.md"),
    ):
        data = (root / source_name).read_bytes()
        payloads.append((archive_name, data, zipfile.ZIP_DEFLATED))

    entries = [
        {"path": name, "size": len(data), "sha256": _sha256(data)}
        for name, data, _ in sorted(payloads, key=lambda item: item[0])
    ]
    manifest = {
        "schema_version": "1.0",
        "artifact_kind": "dsnnml_windows10_docker_test_release",
        "platform": "Windows 10 + Docker Desktop Linux containers",
        "production_eligible": False,
        "python_runtime": "CPython 3.8 Linux x86_64 container",
        "base_image": {
            "reference": "python:3.8.20-slim-bookworm",
            "image_id": "sha256:1d52838af602b4b5a831beb13a0e4d073280665ea7be7f69ce2382f29c5a613f",
            "platform": "linux/amd64",
            "archive": "images/python-3.8.20-slim-bookworm-linux-amd64.tar",
        },
        "file_count": len(entries),
        "wheel_count": 47,
        "files": entries,
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode(
        "utf-8"
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    prefix = output.stem
    with zipfile.ZipFile(output, "w", allowZip64=True) as archive:
        for name, data, compress_type in sorted(payloads, key=lambda item: item[0]):
            archive.writestr(
                _zip_info(f"{prefix}/{name}", compress_type=compress_type), data
            )
        archive.writestr(
            _zip_info(
                f"{prefix}/WINDOWS-DEPLOYMENT-MANIFEST.json",
                compress_type=zipfile.ZIP_DEFLATED,
            ),
            manifest_bytes,
        )

    archive_bytes = output.read_bytes()
    return {
        "archive": str(output),
        "size": len(archive_bytes),
        "sha256": _sha256(archive_bytes),
        "file_count": len(entries),
        "wheel_count": 47,
        "manifest_sha256": _sha256(manifest_bytes),
    }


def main(argv: Iterable[str] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--wheelhouse", type=Path, required=True)
    parser.add_argument("--base-image-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = build_windows_bundle(
        args.root, args.wheelhouse, args.base_image_archive, args.output
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
