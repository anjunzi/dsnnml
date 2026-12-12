"""Verify full image source plus the existing .py/.json/.txt package contract.

Run with python -I: application imports must come from installed site-packages.
The raw protocol and README remain in the separately verified source tree.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(source, installed, manifest_sha256):
    source, installed = Path(source), Path(installed)
    manifest = source / "delivery-source-manifest.json"
    if digest(manifest) != manifest_sha256:
        raise ValueError("embedded source manifest differs")
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    for name, expected in files.items():
        path = source / name
        if path.is_symlink() or digest(path) != expected:
            raise ValueError("embedded source differs: " + name)
    # Same payload scope as audit_wheel_identity._package_files and setuptools.
    suffixes = {".py", ".json", ".txt"}
    expected = {name[7:]: h for name, h in files.items()
                if name.startswith("dsnnml/") and Path(name).suffix in suffixes}
    actual = {p.relative_to(installed).as_posix(): digest(p) for p in installed.rglob("*")
              if p.is_file() and p.suffix in suffixes}
    if not expected or actual != expected:
        raise ValueError("installed package file set/content differs")
    return dict(source_files=len(files), installed_files=len(actual))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--torch-version", required=True)
    args = parser.parse_args()
    import torch

    import dsnnml
    installed = Path(dsnnml.__file__).parent
    if (not str(installed).startswith("/usr/local/lib/python3.8/site-packages/")
            or sys.version_info[:3] != (3, 8, 20) or torch.__version__ != args.torch_version):
        raise ValueError("installed origin or Python/torch identity differs")
    print(json.dumps(verify(Path("/opt/dsnnml"), installed, args.manifest_sha256)))


if __name__ == "__main__":
    main()
