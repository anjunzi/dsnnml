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
    if kind == "dsnnml_release" and "delivery_identity" in manifest:
        verify_delivery_identity(root, manifest)
    return manifest


def verify_delivery_identity(root, manifest):
    """New releases carry independent labels; frozen legacy packages stay intact."""
    identity = manifest["delivery_identity"]
    version = identity["package_version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+", version) or not re.fullmatch(
            r"REL-" + re.escape(version) + r"-\d{8}\.[1-9]\d*", identity["release_version"]):
        raise ValueError("release version differs from software version")
    if not re.fullmatch(r"ENV-PY38-LINUX-AMD64-\d{8}\.[1-9]\d*", identity["environment_version"]):
        raise ValueError("invalid environment version")
    if identity.get("mode") == "new_environment":
        for name in ("plan_sha256", "contract_sha256", "wheel_dependency_contract_sha256"):
            if not re.fullmatch(r"[0-9a-f]{64}", identity[name]):
                raise ValueError("invalid new environment binding")
        if ("environment-reuse.json" in manifest["files"] or "baseline_release_sha256" in identity
                or "reuse_report_sha256" in identity):
            raise ValueError("fresh pairing cannot claim environment reuse")
        wheels = [digest for path, digest in manifest["files"].items() if PurePosixPath(path).match("wheel/*.whl")
                  and path.count("/") == 1]
        if "wheel-identity.json" not in manifest["files"] or wheels != [manifest["wheel_sha256"]]:
            raise ValueError("missing or substituted application wheel")
        wheel = json.loads((Path(root) / "wheel-identity.json").read_text(encoding="utf-8"), object_pairs_hook=_unique)
        if wheel["wheel_sha256"] != manifest["wheel_sha256"]:
            raise ValueError("wheel identity differs")
        return
    if "mode" in identity:
        raise ValueError("unsupported delivery mode")
    for name in ("baseline_release_sha256", "contract_sha256", "reuse_report_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", identity[name]):
            raise ValueError("invalid delivery identity digest")
    if manifest["files"].get("environment-reuse.json") != identity["reuse_report_sha256"]:
        raise ValueError("reuse decision digest differs")
    report_path = Path(root) / "environment-reuse.json"
    if report_path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("oversized reuse report")
    report = json.loads(report_path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    if (report.get("schema_version") != "1.0" or report.get("kind") != "environment_reuse_decision"
            or report.get("reusable") is not True or report.get("differences") != []
            or report.get("decision") != "reuse" or report.get("preparation_config_checked") is not True
            or report.get("offline_application_acceptance_required") is not True
            or report.get("production_approved") is not False
            or report.get("environment_sha256") != manifest["environment_sha256"]
            or report.get("environment_images") != manifest["environment_images"]):
        raise ValueError("release reuse decision/binding differs")
    for name in ("environment_version", "release_version", "package_version",
                 "baseline_release_sha256", "contract_sha256"):
        if report.get(name) != identity[name]:
            raise ValueError("release version/report identity differs")
    if not re.fullmatch(r"[0-9a-f]{64}", report.get("wheel_dependency_contract_sha256", "")):
        raise ValueError("wheel dependency validation missing")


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
    parser.add_argument("--environment-version")
    parser.add_argument("--release-version")
    args = parser.parse_args(argv)
    try:
        environment = verify_environment(args.environment, args.environment_sha256)
        if bool(args.release) != bool(args.release_sha256):
            raise ValueError("release directory and independent digest required together")
        if (args.environment_version or args.release_version) and not (
                args.release and args.environment_version and args.release_version):
            raise ValueError("version check requires release and both independent version labels")
        if args.release:
            release = verify_package(args.release, args.release_sha256, "dsnnml_release")
            if release.get("environment_sha256") != args.environment_sha256 or release.get(
                "environment_images"
            ) != {key: value["image_id"] for key, value in environment["images"].items()}:
                raise ValueError("release environment binding differs")
            identity = release.get("delivery_identity", {})
            if "environment_version" in environment and identity.get("environment_version") != environment["environment_version"]:
                raise ValueError("embedded environment version differs")
            if identity.get("mode") == "new_environment" and any(
                    environment.get(key) != identity[key] for key in ("environment_version", "plan_sha256", "contract_sha256")):
                raise ValueError("new environment and release build inputs differ")
            if args.release_version and (release.get("delivery_identity", {}).get("release_version") != args.release_version
                    or release.get("delivery_identity", {}).get("environment_version") != args.environment_version):
                raise ValueError("independently expected delivery version differs")
        print(
            json.dumps(
                dict(
                    environment_verified=True,
                    release_verified=bool(args.release),
                    version_identity_verified=bool(args.release and "delivery_identity" in release),
                    expected_versions_checked=bool(args.release_version),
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
