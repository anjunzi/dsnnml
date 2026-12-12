from __future__ import annotations

import json
import typing as _typing
from pathlib import Path

import pytest

from dsnnml.service import wheelhouse
from tests.service.test_wheel_archive import write_wheel


def _write_fake_wheels(output_dir: Path, expected: _typing.Dict[str, str]) -> None:
    for name, version in expected.items():
        filename_name = name.replace("-", "_")
        write_wheel(output_dir / f"{filename_name}-{version}-py3-none-any.whl", name, version)


def test_lock_and_delivery_inputs_define_exactly_47_distributions():
    lock_file = (
        Path(__file__).resolve().parents[2]
        / "deployment"
        / "docker"
        / "requirements-service-py38.lock"
    )

    expected = wheelhouse.expected_distributions(lock_file)

    assert len(wheelhouse.parse_lock_file(lock_file)) == 43
    assert len(expected) == 47
    assert expected["torch"] == "2.4.1+cpu"
    assert expected["pip"] == "25.0.1"


@pytest.mark.parametrize(
    "value, message",
    [
        ("http://packages.example.com/simple", "HTTPS"),
        ("https://user:secret@packages.example.com/simple", "credentials"),
        ("https://packages.example.com/simple?token=secret", "query"),
        (" https://packages.example.com/simple", "whitespace"),
        ("https://packages.example.com/with space/simple", "whitespace"),
        ("https://packages.example.com/simple\n", "control"),
    ],
)
def test_index_url_rejects_unsafe_values(value: str, message: str):
    with pytest.raises(ValueError, match=message):
        wheelhouse.validate_index_url(value, "test index")


def test_manifest_hashes_exact_wheels_without_persisting_index_urls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    lock_file = (
        Path(__file__).resolve().parents[2]
        / "deployment"
        / "docker"
        / "requirements-service-py38.lock"
    )
    expected = wheelhouse.expected_distributions(lock_file)
    _write_fake_wheels(tmp_path, expected)
    monkeypatch.setattr(wheelhouse.platform, "python_version", lambda: "3.8.20")

    manifest = wheelhouse.build_wheelhouse_manifest(
        output_dir=tmp_path,
        lock_file=lock_file,
        expected=expected,
        generated_at="2026-08-12T00:00:00+00:00",
    )

    serialized = json.dumps(manifest)
    assert manifest["file_count"] == 47
    assert len(manifest["files"]) == 47
    assert manifest["target"]["python_abi"] == "cp38"
    assert manifest["aggregate_sha256"].startswith("sha256:")
    assert all(item["size_bytes"] > 0 for item in manifest["files"])
    assert "index_url" not in serialized
    assert "packages.example.com" not in serialized


def test_verifier_recomputes_manifest_and_detects_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    lock_file = (
        Path(__file__).resolve().parents[2]
        / "deployment"
        / "docker"
        / "requirements-service-py38.lock"
    )
    expected = wheelhouse.expected_distributions(lock_file)
    _write_fake_wheels(tmp_path, expected)
    monkeypatch.setattr(wheelhouse, "require_linux_cpython38", lambda: None)
    monkeypatch.setattr(wheelhouse.platform, "python_version", lambda: "3.8.20")
    manifest = wheelhouse.build_wheelhouse_manifest(
        output_dir=tmp_path,
        lock_file=lock_file,
        expected=expected,
        generated_at="2026-08-12T00:00:00+00:00",
    )
    wheelhouse.write_new_manifest(tmp_path / wheelhouse.MANIFEST_NAME, manifest)

    verified = wheelhouse.verify_wheelhouse(wheelhouse_dir=tmp_path, lock_file=lock_file)

    assert verified == manifest
    first_wheel = next(tmp_path.glob("*.whl"))
    first_wheel.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="invalid wheel archive"):
        wheelhouse.verify_wheelhouse(wheelhouse_dir=tmp_path, lock_file=lock_file)


def test_manifest_rejects_missing_extra_duplicate_and_non_wheel_entries(tmp_path: Path):
    expected = {"demo": "1.0"}
    with pytest.raises(ValueError, match="missing"):
        wheelhouse.build_wheelhouse_manifest(
            output_dir=tmp_path,
            lock_file=Path(__file__),
            expected=expected,
        )

    (tmp_path / "demo-1.0-py3-none-any.whl").write_bytes(b"demo")
    (tmp_path / "unexpected.txt").write_text("not a wheel", encoding="utf-8")
    with pytest.raises(ValueError, match="non-wheel"):
        wheelhouse.build_wheelhouse_manifest(
            output_dir=tmp_path,
            lock_file=Path(__file__),
            expected=expected,
        )


def test_manifest_rejects_incompatible_wheel_tag(tmp_path: Path):
    (tmp_path / "demo-1.0-cp39-cp39-win_amd64.whl").write_bytes(b"wrong target")

    with pytest.raises(ValueError, match="incompatible"):
        wheelhouse.build_wheelhouse_manifest(
            output_dir=tmp_path,
            lock_file=Path(__file__),
            expected={"demo": "1.0"},
        )


def test_manifest_rejects_symlinked_wheel(tmp_path: Path):
    target = tmp_path / "target.bin"
    target.write_bytes(b"outside identity")
    link = tmp_path / "demo-1.0-py3-none-any.whl"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("current platform does not permit test symlinks")

    with pytest.raises(ValueError, match="non-wheel"):
        wheelhouse.build_wheelhouse_manifest(
            output_dir=tmp_path,
            lock_file=Path(__file__),
            expected={"demo": "1.0"},
        )

def test_output_directory_must_exist_and_be_empty(tmp_path: Path):
    missing = tmp_path / "missing"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        wheelhouse.require_empty_directory(missing)

    (tmp_path / "existing.whl").write_bytes(b"existing")
    with pytest.raises(FileExistsError, match="must be empty"):
        wheelhouse.require_empty_directory(tmp_path)


def test_lock_parser_rejects_ranges_and_duplicate_normalized_names(tmp_path: Path):
    ranged = tmp_path / "ranged.lock"
    ranged.write_text("demo>=1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not an exact pin"):
        wheelhouse.parse_lock_file(ranged)

    duplicate = tmp_path / "duplicate.lock"
    duplicate.write_text("Demo_Name==1\ndemo-name==1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        wheelhouse.parse_lock_file(duplicate)


def test_downloader_uses_argv_binary_only_and_never_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    observed = {}

    def fake_run(command, check, env):
        observed["command"] = command
        observed["check"] = check
        observed["env"] = env

    monkeypatch.setattr(wheelhouse.subprocess, "run", fake_run)
    wheelhouse._download(tmp_path, "https://packages.example.com/simple", ["demo==1"])

    assert observed["check"] is True
    assert "--only-binary=:all:" in observed["command"]
    assert "--no-deps" in observed["command"]
    assert "--no-cache-dir" in observed["command"]
    assert observed["command"][-1] == "demo==1"


def test_downloader_isolates_pip_settings_without_changing_host(monkeypatch, tmp_path):
    import os
    monkeypatch.setenv("PIP_EXTRA_INDEX_URL", "https://unreviewed.invalid/simple")
    monkeypatch.setenv("PIP_FIND_LINKS", "unreviewed-wheels")
    monkeypatch.setenv("PIP_CONFIG_FILE", "unreviewed.ini")
    monkeypatch.setenv("PIP_TRUSTED_HOST", "unreviewed.invalid")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example:8080")
    original = dict(os.environ)
    calls = []
    monkeypatch.setattr(wheelhouse.subprocess, "run", lambda *a, **kw: calls.append((a, kw)))
    wheelhouse._download(tmp_path, "https://reviewed.example/simple", ["demo==1"])
    command, = calls[0][0]
    env = calls[0][1]["env"]
    assert {k: v for k, v in env.items() if k.upper().startswith("PIP_")} == {"PIP_CONFIG_FILE": os.devnull}
    assert env["HTTPS_PROXY"] == original["HTTPS_PROXY"]
    assert command[command.index("--index-url") + 1] == "https://reviewed.example/simple"
    assert dict(os.environ) == original
