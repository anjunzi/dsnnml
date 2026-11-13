"""Portable stdlib-only split package verification; never load or run images."""

import argparse
import hashlib
import json
import re
import stat
import tarfile
from pathlib import Path, PurePosixPath

try:
    from .offline_delivery_archive import verify_archive
except ImportError:
    from offline_delivery_archive import verify_archive


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def safe_name(name):
    if (
        not isinstance(name, str)
        or not name
        or "\\" in name
        or ":" in name
        or any(ord(char) < 32 for char in name)
        or PurePosixPath(name).is_absolute()
        or any(part in {"", ".", ".."} for part in name.split("/"))
    ):
        raise ValueError("unsafe package path")
    return name


def inventory(root):
    root = Path(root).absolute()
    for path in [root] + list(root.parents):
        if path.is_symlink() or (
            path.exists() and getattr(path.stat(), "st_file_attributes", 0) & 1024
        ):
            raise ValueError("linked package path")
    if not root.is_dir():
        raise ValueError("package directory missing")
    files = {}
    for path in root.rglob("*"):
        name = safe_name(path.relative_to(root).as_posix())
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
            raise ValueError("linked package entry")
        if stat.S_ISREG(info.st_mode):
            files[name] = sha(path)
        elif not stat.S_ISDIR(info.st_mode):
            raise ValueError("non-regular package entry")
    if len(files) > 20000 or len({name.casefold() for name in files}) != len(files):
        raise ValueError("oversized or ambiguous package file set")
    return files


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def checksum_text(files):
    return "".join(value + "  " + name + "\n" for name, value in sorted(files.items()))


def verify_package(root, expected, kind):
    root = Path(root)
    name = "environment-manifest.json" if kind == "dsnnml_environment" else "release-manifest.json"
    if not re.fullmatch(r"[0-9a-f]{64}", expected or ""):
        raise ValueError("independently approved manifest SHA256 required")
    files = inventory(root)
    if files.get(name) != expected or (root / name).stat().st_size > 4 * 1024 * 1024:
        raise ValueError("manifest identity differs")
    manifest = json.loads((root / name).read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if (
        manifest.get("schema_version") != "1.0"
        or manifest.get("kind") != kind
        or manifest.get("python") != "3.8.20"
        or manifest.get("platform") != "linux/amd64"
        or manifest.get("production_approved") is not False
    ):
        raise ValueError("unsupported package identity/scope")
    expected_files = manifest["files"]
    if not isinstance(expected_files, dict) or not expected_files:
        raise ValueError("empty file manifest")
    for relative, digest in expected_files.items():
        safe_name(relative)
        if relative in {name, "SHA256SUMS"} or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("invalid file digest/manifest recursion")
    observed = {key: value for key, value in files.items() if key not in {name, "SHA256SUMS"}}
    if observed != expected_files:
        raise ValueError("package file set or content differs")
    checks = dict(expected_files, **{name: expected})
    if (root / "SHA256SUMS").read_bytes() != checksum_text(checks).encode("utf-8"):
        raise ValueError("checksum table differs")
    return manifest


def verify_environment(root, expected):
    manifest = verify_package(root, expected, "dsnnml_environment")
    if set(manifest["images"]) != {"cpu", "gpu"}:
        raise ValueError("CPU/GPU environment identities required")
    verify_archive(Path(root) / "images.tar", manifest["images"])
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment", required=True, type=Path)
    parser.add_argument("--environment-sha256", required=True)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--release-sha256")
    args = parser.parse_args(argv)
    try:
        environment = verify_environment(args.environment, args.environment_sha256)
        if bool(args.release) != bool(args.release_sha256):
            raise ValueError("release directory and independent digest required together")
        if args.release:
            release = verify_package(args.release, args.release_sha256, "dsnnml_release")
            if release.get("environment_sha256") != args.environment_sha256 or release.get(
                "environment_images"
            ) != {key: value["image_id"] for key, value in environment["images"].items()}:
                raise ValueError("release environment binding differs")
        print(
            json.dumps(
                dict(
                    environment_verified=True,
                    release_verified=bool(args.release),
                    production_approved=False,
                )
            )
        )
        return 0
    except (ValueError, KeyError, TypeError, OSError, tarfile.TarError) as error:
        print(json.dumps(dict(verified=False, error=str(error))))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
