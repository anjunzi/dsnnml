import json
import zipfile
from pathlib import Path

import pytest

from scripts.build_windows_test_bundle import build_windows_bundle

ROOT = Path(__file__).resolve().parents[2]


def _fake_wheelhouse(path: Path, count: int = 47) -> None:
    path.mkdir()
    for index in range(count):
        (path / f"package_{index:02d}-1.0-py3-none-any.whl").write_bytes(
            f"wheel-{index}".encode("ascii")
        )
    (path / "wheelhouse-manifest.json").write_text("{}\n", encoding="utf-8")


def test_windows_bundle_has_one_root_and_required_payloads(tmp_path):
    wheelhouse = tmp_path / "wheelhouse"
    _fake_wheelhouse(wheelhouse)
    base_image = tmp_path / "base-image.tar"
    base_image.write_bytes(b"docker-image")
    output = tmp_path / "dsnnml-windows10-test.zip"

    result = build_windows_bundle(ROOT, wheelhouse, base_image, output)

    assert result["wheel_count"] == 47
    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())
        prefix = "dsnnml-windows10-test/"
        manifest = json.loads(
            archive.read(prefix + "WINDOWS-DEPLOYMENT-MANIFEST.json")
        )
    assert prefix + "Deploy-Windows10.ps1" in names
    assert prefix + "README.md" in names
    assert prefix + "source/deployment/docker/Dockerfile.offline" in names
    assert prefix + "source/deployment/windows/compose.windows-test.yaml" in names
    assert prefix + "wheelhouse/wheelhouse-manifest.json" in names
    assert (
        prefix + "images/python-3.8.20-slim-bookworm-linux-amd64.tar" in names
    )
    assert manifest["production_eligible"] is False
    assert manifest["wheel_count"] == 47
    assert manifest["base_image"]["platform"] == "linux/amd64"
    assert manifest["file_count"] == len(names) - 1


def test_windows_bundle_rejects_incomplete_wheelhouse(tmp_path):
    wheelhouse = tmp_path / "wheelhouse"
    _fake_wheelhouse(wheelhouse, count=46)
    base_image = tmp_path / "base-image.tar"
    base_image.write_bytes(b"docker-image")

    with pytest.raises(ValueError, match="exactly 47 wheels"):
        build_windows_bundle(ROOT, wheelhouse, base_image, tmp_path / "bad.zip")
