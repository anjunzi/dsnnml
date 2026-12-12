"""Split package verification at the portable command boundary, no Docker."""

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from tests.deployment.test_offline_delivery import exported_fixture

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(tmp_path):
    root = exported_fixture(tmp_path)
    original = json.loads((root / "delivery.json").read_text())
    manifest = {
        "schema_version": "1.0",
        "kind": "dsnnml_environment",
        "python": "3.8.20",
        "platform": "linux/amd64",
        "images": original["images"],
        "files": {name: digest(root / name) for name in ("images.tar", "delivery.json")},
        "production_approved": False,
    }
    path = root / "environment-manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    checks = dict(manifest["files"], **{path.name: digest(path)})
    (root / "SHA256SUMS").write_bytes(
        "".join(h + "  " + n + "\n" for n, h in sorted(checks.items())).encode("utf-8")
    )
    return root, digest(path)


def cli(*args):
    return subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/split_delivery_verify.py"), *map(str, args)],
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_verified_environment_is_not_application_or_production_approval(tmp_path):
    root, pin = environment(tmp_path)
    result = cli("--environment", root, "--environment-sha256", pin)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(result.stdout)
    assert report["environment_verified"] is True
    assert report["release_verified"] is False
    assert report["production_approved"] is False


def test_release_requires_the_exact_environment_manifest_and_images(tmp_path):
    env, pin = environment(tmp_path)
    release = tmp_path / "release"
    release.mkdir()
    (release / "README.md").write_bytes(b"synthetic release")
    images = json.loads((env / "environment-manifest.json").read_text())["images"]
    value = dict(
        schema_version="1.0",
        kind="dsnnml_release",
        python="3.8.20",
        platform="linux/amd64",
        environment_sha256=pin,
        environment_images={k: v["image_id"] for k, v in images.items()},
        files={"README.md": digest(release / "README.md")},
        production_approved=False,
    )
    manifest = release / "release-manifest.json"
    manifest.write_text(json.dumps(value), encoding="utf-8")
    checks = dict(value["files"], **{manifest.name: digest(manifest)})
    (release / "SHA256SUMS").write_bytes(
        "".join(h + "  " + n + "\n" for n, h in sorted(checks.items())).encode()
    )
    result = cli(
        "--environment",
        env,
        "--environment-sha256",
        pin,
        "--release",
        release,
        "--release-sha256",
        digest(manifest),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["release_verified"] is True
    # An independently pinned but incompatible package must still be refused.
    value["environment_images"]["cpu"] = "sha256:" + "0" * 64
    manifest.write_text(json.dumps(value), encoding="utf-8")
    checks[manifest.name] = digest(manifest)
    (release / "SHA256SUMS").write_bytes(
        "".join(h + "  " + n + "\n" for n, h in sorted(checks.items())).encode()
    )
    refused = cli(
        "--environment",
        env,
        "--environment-sha256",
        pin,
        "--release",
        release,
        "--release-sha256",
        digest(manifest),
    )
    assert refused.returncode == 1 and "environment" in refused.stdout


@pytest.mark.parametrize("fault", ["missing", "extra", "bytes", "checksums", "pin"])
def test_environment_changes_are_refused_without_loading_images(tmp_path, fault):
    root, pin = environment(tmp_path)
    if fault == "missing":
        (root / "images.tar").unlink()
    elif fault == "extra":
        (root / "unexpected.txt").write_bytes(b"extra")
    elif fault == "bytes":
        with (root / "images.tar").open("ab") as stream:
            stream.write(b"tamper")
    elif fault == "checksums":
        (root / "SHA256SUMS").write_bytes(b"replaced")
    else:
        pin = "0" * 64
    result = cli("--environment", root, "--environment-sha256", pin)
    assert result.returncode == 1, result.stdout + result.stderr


def test_release_zip_uses_linux_utf8_filenames_even_when_built_on_windows(tmp_path):
    from scripts.split_delivery import seal

    root = tmp_path / "release"
    root.mkdir()
    name = "交付说明.md"
    (root / name).write_bytes(b"delivery")
    pin = seal(root, "dsnnml_release")["manifest_sha256"]
    path = tmp_path / "release.zip"
    result = subprocess.run([
        sys.executable, "-B", "-m", "scripts.split_delivery", "archive", "--directory", str(root),
        "--manifest-sha256", pin, "--kind", "dsnnml_release", "--output", str(path),
    ], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    with zipfile.ZipFile(path) as archive:
        entry = archive.getinfo("release/" + name)
        assert entry.create_system == 3 and entry.flag_bits & 0x800
        assert archive.read(entry) == b"delivery"
    if sys.platform.startswith("linux"):
        subprocess.run(["unzip", "-q", str(path), "-d", str(tmp_path / "unpacked")], check=True)
        assert (tmp_path / "unpacked/release" / name).read_bytes() == b"delivery"


def test_transport_archive_requires_matching_pin_and_new_destination(tmp_path):
    root, pin = environment(tmp_path)
    output = tmp_path / "transport.zip"
    command = [
        sys.executable,
        "-B",
        "-m",
        "scripts.split_delivery",
        "archive",
        "--directory",
        str(root),
        "--manifest-sha256",
        pin,
        "--kind",
        "dsnnml_environment",
        "--output",
        str(output),
    ]
    done = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stdout + done.stderr
    first = digest(output)
    with zipfile.ZipFile(output) as archive:
        assert set(archive.namelist()) == {root.name + "/" + p.name for p in root.iterdir()}
    refused = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True, timeout=30)
    assert refused.returncode != 0 and digest(output) == first


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a\\b", "a:b", "a//b", "a/./b"])
def test_re_signed_unsafe_manifest_paths_are_rejected(tmp_path, name):
    root, _ = environment(tmp_path)
    path = root / "environment-manifest.json"
    value = json.loads(path.read_text())
    value["files"][name] = "0" * 64
    path.write_text(json.dumps(value), encoding="utf-8")
    result = cli("--environment", root, "--environment-sha256", digest(path))
    assert result.returncode == 1 and "unsafe" in result.stdout


def test_offline_compose_has_only_one_service_and_no_dependency_installation():
    import yaml

    deployment = ROOT / "deployment/docker"
    compose = yaml.safe_load((deployment / "compose.offline.yaml").read_text())
    assert set(compose["services"]) == {"api"}
    api = compose["services"]["api"]
    assert api["pull_policy"] == "never" and api["read_only"] is True
    assert api["user"] == "10001:10001" and api["cap_drop"] == ["ALL"]
    assert api["tmpfs"] == ["/tmp:size=1g,mode=1777"]
    assert compose["networks"]["offline"]["driver"] == "bridge"
    assert compose["networks"]["offline"].get("internal", False) is False
    assert api["ports"] == ["127.0.0.1:${DSNNML_PORT:-8080}:8080"]
    assert api["environment"]["GRPC_ENABLE_FORK_SUPPORT"] == "0"
    assert api["volumes"][0]["read_only"] is True
    assert all(v["bind"]["create_host_path"] is False for v in api["volumes"])
    application = (deployment / "Dockerfile.application").read_text()
    assert "pip install --no-index --no-deps /tmp/application-wheel/*.whl" in application
    assert "offline_delivery_identity.py" in application
    assert "COPY . " not in (deployment / "Dockerfile.runtime").read_text()
