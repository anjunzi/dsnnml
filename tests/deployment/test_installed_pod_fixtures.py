"""Exercise fixture isolation through files and an actual new interpreter."""

import os
import subprocess
import sys

import pytest

from scripts import installed_pod_fixtures as fixtures


def _source(root):
    for name in ("tests", "contracts", "examples", "sample_data", "configs"):
        (root / name).mkdir(parents=True)
        (root / name / "input.txt").write_text(name, encoding="utf-8")
    (root / "pyproject.toml").write_text('[project]\nname="fixture"\n', encoding="utf-8")
    (root / "dsnnml").mkdir()
    (root / "dsnnml/__init__.py").write_text('ORIGIN="source"\n', encoding="utf-8")
    return root


def test_staged_fixture_cwd_cannot_shadow_installed_package(tmp_path):
    source = _source(tmp_path / "source")
    installed = tmp_path / "installed"
    (installed / "dsnnml").mkdir(parents=True)
    (installed / "dsnnml/__init__.py").write_text('ORIGIN="installed"\n', encoding="utf-8")
    target = tmp_path / "isolated-fixtures"
    manifest = fixtures.stage_fixtures(source, target)
    assert not (target / "dsnnml").exists()
    assert (target / "sample_data/input.txt").read_text(encoding="utf-8") == "sample_data"
    environment = dict(os.environ, PYTHONPATH=str(installed), PYTHONDONTWRITEBYTECODE="1")
    for cwd, expected in ((source, "source"), (target, "installed")):
        result = subprocess.run([sys.executable, "-B", "-c", "import dsnnml; print(dsnnml.ORIGIN)"],
            cwd=str(cwd), env=environment, capture_output=True, text=True, check=True, timeout=15,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        assert result.stdout.strip() == expected
    assert fixtures.verify_fixtures(source, target, manifest) == manifest


@pytest.mark.parametrize("side", ["source", "target"])
@pytest.mark.parametrize("change", ["changed", "removed", "added"])
def test_fixture_identity_rejects_input_drift(tmp_path, side, change):
    source = _source(tmp_path / "source")
    target = tmp_path / "fixtures"
    manifest = fixtures.stage_fixtures(source, target)
    root = source if side == "source" else target
    path = root / "sample_data/input.txt"
    if change == "changed":
        path.write_text("replacement", encoding="utf-8")
    elif change == "removed":
        path.unlink()
    else:
        (root / "examples/new.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="identity changed"):
        fixtures.verify_fixtures(source, target, manifest)


def test_isolated_fixture_rejects_added_algorithm_package(tmp_path):
    source = _source(tmp_path / "source")
    target = tmp_path / "fixtures"
    manifest = fixtures.stage_fixtures(source, target)
    (target / "dsnnml").mkdir()
    with pytest.raises(ValueError, match="unexpected isolated fixture"):
        fixtures.verify_fixtures(source, target, manifest)


def test_fixture_staging_never_replaces_existing_evidence(tmp_path):
    source = _source(tmp_path / "source")
    target = tmp_path / "fixtures"
    manifest = fixtures.stage_fixtures(source, target)
    with pytest.raises(ValueError, match="fresh fixture target"):
        fixtures.stage_fixtures(source, target)
    assert fixtures.verify_fixtures(source, target, manifest) == manifest


def test_fixture_manifest_has_platform_independent_order(tmp_path):
    source = _source(tmp_path / "source")
    for name in ("Zeta.json", "alpha.json"):
        (source / "examples" / name).write_text("{}", encoding="utf-8")
    manifest = fixtures.stage_fixtures(source, tmp_path / "fixtures")
    paths = [entry["path"] for entry in manifest["files"]]
    assert paths == sorted(paths)
    assert paths.index("examples/Zeta.json") < paths.index("examples/alpha.json")
