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
    assert manifest["base_image"]["image_id"] == "sha256:1d52838af602b4b5a831beb13a0e4d073280665ea7be7f69ce2382f29c5a613f"
    assert manifest["base_image"]["image_id"] in (ROOT / "deployment/windows/Deploy-Windows10.ps1").read_text("utf-8")
    assert manifest["file_count"] == len(names) - 1


def test_windows_bundle_rejects_incomplete_wheelhouse(tmp_path):
    wheelhouse = tmp_path / "wheelhouse"
    _fake_wheelhouse(wheelhouse, count=46)
    base_image = tmp_path / "base-image.tar"
    base_image.write_bytes(b"docker-image")

    with pytest.raises(ValueError, match="exactly 47 wheels"):
        build_windows_bundle(ROOT, wheelhouse, base_image, tmp_path / "bad.zip")


@pytest.mark.parametrize("target", ["README.md", "design/new.zip", "tests/nested/new.zip"])
def test_windows_bundle_rejects_source_output_before_reading_inputs(tmp_path, target):
    root = tmp_path / "source"
    root.mkdir()
    readme = root / "README.md"
    readme.write_bytes(b"preserve source")
    with pytest.raises(ValueError, match="outside release input"):
        build_windows_bundle(root, tmp_path / "missing-wheels",
                             tmp_path / "missing-image.tar", root / target)
    assert readme.read_bytes() == b"preserve source"
    assert not (root / "design").exists()
    assert not (root / "tests").exists()


@pytest.mark.parametrize("target", ["wheelhouse", "wheel", "manifest", "future", "image"])
def test_windows_bundle_preserves_external_inputs(tmp_path, target):
    root = tmp_path / "source"
    root.mkdir()
    wheelhouse = tmp_path / "wheelhouse"
    _fake_wheelhouse(wheelhouse)
    image = tmp_path / "image.tar"
    image.write_bytes(b"preserve image")
    before = {path.name: path.read_bytes() for path in wheelhouse.iterdir()}
    outputs = {"wheelhouse": wheelhouse,
               "wheel": wheelhouse / "package_00-1.0-py3-none-any.whl",
               "manifest": wheelhouse / "wheelhouse-manifest.json",
               "future": wheelhouse / "nested" / "new.zip", "image": image}
    with pytest.raises(ValueError, match="wheelhouse input|base-image input"):
        build_windows_bundle(root, wheelhouse, image, outputs[target])
    assert image.read_bytes() == b"preserve image"
    assert {path.name: path.read_bytes() for path in wheelhouse.iterdir()} == before
