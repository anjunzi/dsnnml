"""Optional delivery profiles through the existing prepare/verify interfaces.

The external pip process is replaced with local, valid wheel archives. Nothing
is downloaded, installed, or executed from these deliberately synthetic wheels.
"""

from pathlib import Path
import json
import subprocess
import sys
import time

import pytest

from dsnnml.service import wheelhouse
from dsnnml.service import wheelhouse_cli, wheelhouse_verify_cli
from scripts import verify_wheelhouse_bootstrap as bootstrap
from tests.service.test_wheel_archive import write_wheel


LOCK = Path(__file__).resolve().parents[2] / "deployment/docker/requirements-service-py38.lock"


@pytest.fixture
def wheel_metadata():
    return {}


@pytest.fixture
def local_packages(monkeypatch, wheel_metadata):
    # Host identity and pip are external boundaries, not internal collaborators.
    monkeypatch.setattr(wheelhouse.platform, "system", lambda: "Linux")
    monkeypatch.setattr(wheelhouse.platform, "machine", lambda: "x86_64")
    calls = []

    def local_pip(command, *, check, env):
        calls.append(command)
        output = Path(command[command.index("--dest") + 1])
        requirements = command[command.index("--index-url") + 2:]
        pins = []
        while requirements:
            item, *requirements = requirements
            if item == "--requirement":
                filename, *requirements = requirements
                pins.extend(line.strip() for line in Path(filename).read_text(encoding="utf-8").splitlines()
                            if line.strip() and not line.lstrip().startswith("#"))
            else:
                pins.append(item)
        for pin in pins:
            name, version = pin.split("==")
            name = name.lower().replace("_", "-")
            if name == "torch":
                version = "2.4.1+cpu"
            write_wheel(output / (name.replace("-", "_") + "-" + version + "-py3-none-any.whl"),
                        name, version, **wheel_metadata.get(name, {}))

    monkeypatch.setattr(wheelhouse.subprocess, "run", local_pip)
    return calls


def prepare(directory, features, lock=LOCK):
    return wheelhouse.prepare_wheelhouse(
        output_dir=directory, lock_file=lock, features=features,
        index_url="https://reviewed.example/simple",
        pytorch_cpu_index_url="https://cpu.example/simple")


def test_grpc_profile_roundtrip_binds_selection_and_lock(tmp_path, local_packages):
    manifest = prepare(tmp_path, ["grpc"])
    assert manifest["schema_version"] == "1.1"
    assert manifest["file_count"] == 49
    assert manifest["inputs"]["features"] == ["grpc"]
    assert manifest["inputs"]["feature_locks"] == [{
        "logical_path": "deployment/docker/requirements-grpc-py38.lock",
        "sha256": wheelhouse.file_sha256(LOCK.with_name("requirements-grpc-py38.lock")),
    }]
    versions = {item["distribution"]: item["version"] for item in manifest["files"]}
    assert versions["grpcio"] == versions["grpcio-tools"] == "1.70.0"
    assert versions["protobuf"] == "5.29.6"
    assert wheelhouse.verify_wheelhouse(wheelhouse_dir=tmp_path, lock_file=LOCK,
                                      features=["grpc"]) == manifest
    assert len(local_packages) == 2  # Verification must never invoke pip.


@pytest.mark.parametrize("features,count", [
    ([], 47), (["fmu"], 53), (["optuna"], 57), (["fmu", "grpc"], 55),
    (["optuna", "grpc"], 59), (["fmu", "optuna"], 63),
    (["optuna", "grpc", "fmu"], 65),
])
def test_profiles_are_additive_and_selection_is_canonical(tmp_path, local_packages, features, count):
    manifest = prepare(tmp_path, features)
    assert manifest["file_count"] == count
    assert manifest["schema_version"] == ("1.1" if features else "1.0")
    if features:
        assert manifest["inputs"]["features"] == sorted(features)
    else:
        assert set(manifest["inputs"]) == {"runtime_lock", "build_tools", "pytorch"}
    assert wheelhouse.verify_wheelhouse(wheelhouse_dir=tmp_path, lock_file=LOCK,
                                      features=list(reversed(features))) == manifest


def test_profile_refuses_missing_transitive_dependency_before_manifest(tmp_path, local_packages, wheel_metadata):
    wheel_metadata["grpcio-tools"] = {"requires_dist": ["absent-library>=1"]}
    with pytest.raises(ValueError, match="missing dependency.*absent-library"):
        prepare(tmp_path, ["grpc"])
    assert not (tmp_path / wheelhouse.MANIFEST_NAME).exists()


@pytest.mark.parametrize("headers,message", [
    ({"requires_dist": ["protobuf>=6"]}, "dependency version conflict"),
    ({"requires_dist": ["protobuf @ https://unapproved.invalid/p.whl"]}, "direct URL"),
    ({"requires_python": ">=3.9"}, "Requires-Python"),
    ({"requires_dist": ["protobuf[unknown-extra]>=5"]}, "undeclared extra"),
])
def test_profile_rejects_incompatible_metadata(tmp_path, local_packages, wheel_metadata, headers, message):
    wheel_metadata["grpcio-tools"] = headers
    with pytest.raises(ValueError, match=message):
        prepare(tmp_path, ["grpc"])
    assert not (tmp_path / wheelhouse.MANIFEST_NAME).exists()


@pytest.mark.parametrize("activate_extra", [False, True])
def test_target_markers_and_transitive_extras_are_resolved(tmp_path, local_packages, wheel_metadata, activate_extra):
    wheel_metadata["grpcio-tools"] = {"requires_dist": [
        'windows-only; sys_platform == "win32"', 'future-only; python_version >= "3.9"',
        "protobuf[codec]>=5" if activate_extra else "protobuf>=5",
    ]}
    wheel_metadata["protobuf"] = {"provides_extra": ["codec"], "requires_dist": [
        'absent-codec>=1; extra == "codec"',
    ]}
    if activate_extra:
        with pytest.raises(ValueError, match="missing dependency.*absent-codec"):
            prepare(tmp_path, ["grpc"])
    else:
        manifest = prepare(tmp_path, ["grpc"])
        assert manifest["file_count"] == 49


def test_stdlib_bootstrap_requires_the_same_explicit_profile_selection(tmp_path, local_packages):
    manifest = prepare(tmp_path, ["grpc", "fmu", "optuna"])
    path = tmp_path / wheelhouse.MANIFEST_NAME
    kwargs = dict(wheelhouse_dir=tmp_path, manifest_path=path, lock_file=LOCK,
                  expected_manifest_sha256=wheelhouse.file_sha256(path))
    assert bootstrap.verify_bootstrap(**kwargs, features=["optuna", "fmu", "grpc"]) == manifest
    with pytest.raises(ValueError):
        bootstrap.verify_bootstrap(**kwargs)
    with pytest.raises(ValueError):
        bootstrap.verify_bootstrap(**kwargs, features=["grpc"])


def test_cli_explicit_feature_roundtrip(tmp_path, local_packages, capsys):
    assert wheelhouse_cli.main([
        "--output-dir", str(tmp_path), "--lock-file", str(LOCK),
        "--index-url", "https://reviewed.example/simple",
        "--pytorch-cpu-index-url", "https://cpu.example/simple",
        "--feature", "grpc", "--feature", "fmu",
    ]) == 0
    assert wheelhouse_verify_cli.main([
        "--wheelhouse-dir", str(tmp_path), "--lock-file", str(LOCK),
        "--feature", "fmu", "--feature", "grpc",
    ]) == 0
    path = tmp_path / wheelhouse.MANIFEST_NAME
    assert bootstrap.main([
        "--wheelhouse-dir", str(tmp_path), "--lock-file", str(LOCK),
        "--manifest", str(path), "--expected-manifest-sha256", wheelhouse.file_sha256(path),
        "--feature", "grpc", "--feature", "fmu",
    ]) == 0
    assert len(local_packages) == 2


@pytest.mark.parametrize("features", [["grpc", "grpc"], ["unknown"], ["../grpc"], "grpc", None, [1]])
def test_invalid_selection_is_rejected_before_pip(tmp_path, local_packages, features):
    with pytest.raises(ValueError):
        prepare(tmp_path, features)
    assert local_packages == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("change", ["base-conflict", "missing-lock", "missing-wheel", "wheel-bytes", "manifest", "lock-bytes"])
def test_profile_inputs_and_files_fail_closed(tmp_path, local_packages, change):
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    lock = lock_dir / LOCK.name
    lock.write_bytes(LOCK.read_bytes())
    feature = lock.with_name("requirements-grpc-py38.lock")
    feature.write_bytes(LOCK.with_name(feature.name).read_bytes())
    output = tmp_path / "wheels"
    output.mkdir()
    if change == "base-conflict":
        feature.write_text("grpcio==1.70.0\nprotobuf==6.0.0\n", encoding="utf-8")
        with pytest.raises(ValueError, match="replace or duplicate"):
            prepare(output, ["grpc"], lock)
        assert local_packages == []
        return
    if change == "missing-lock":
        feature.unlink()
        with pytest.raises(ValueError, match="feature lock"):
            prepare(output, ["grpc"], lock)
        assert local_packages == []
        return
    manifest = prepare(output, ["grpc"], lock)
    path = output / wheelhouse.MANIFEST_NAME
    reviewed = wheelhouse.file_sha256(path)
    if change == "missing-wheel":
        (output / "grpcio-1.70.0-py3-none-any.whl").unlink()
    elif change == "wheel-bytes":
        (output / "grpcio-1.70.0-py3-none-any.whl").write_bytes(b"tampered")
    elif change == "manifest":
        manifest["inputs"]["features"] = ["fmu"]
        path.write_text(json.dumps(manifest), encoding="utf-8")
    else:
        feature.write_bytes(feature.read_bytes() + b"\n# changed identity\n")
    with pytest.raises(ValueError):
        wheelhouse.verify_wheelhouse(wheelhouse_dir=output, lock_file=lock, features=["grpc"])
    with pytest.raises(ValueError):
        bootstrap.verify_bootstrap(wheelhouse_dir=output, manifest_path=path, lock_file=lock,
                                   expected_manifest_sha256=reviewed, features=["grpc"])
    assert len(local_packages) == 2


def test_extended_manifest_has_a_separate_strict_schema(tmp_path, local_packages):
    from tests.contracts.test_file_contracts import _validate
    root = LOCK.parents[2]
    schema = json.loads((root / "contracts/python-wheelhouse-profiles-manifest.schema.json").read_text(encoding="utf-8"))
    manifest = prepare(tmp_path, ["grpc"])
    _validate(schema, manifest)
    manifest["inputs"]["features"] = ["grpc", "grpc"]
    with pytest.raises(AssertionError):
        _validate(schema, manifest)
    manifest["inputs"]["features"] = ["grpc"]
    manifest["untrusted"] = True
    with pytest.raises(AssertionError):
        _validate(schema, manifest)


@pytest.mark.skipif(sys.platform != "linux", reason="Native CPython3.8/Linux stdlib bootstrap")
def test_bootstrap_runs_without_site_packages(tmp_path, local_packages, monkeypatch):
    prepare(tmp_path, ["grpc"])
    monkeypatch.undo()  # Restore the real external process launcher and host.
    path = tmp_path / wheelhouse.MANIFEST_NAME
    result = subprocess.run([
        sys.executable, "-I", "-S", str(LOCK.parents[2] / "scripts/verify_wheelhouse_bootstrap.py"),
        "--wheelhouse-dir", str(tmp_path), "--lock-file", str(LOCK),
        "--manifest", str(path), "--expected-manifest-sha256", wheelhouse.file_sha256(path),
        "--feature", "grpc",
    ], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["file_count"] == 49


def test_small_profile_roundtrip_stays_within_local_verification_budget(tmp_path, local_packages):
    # Measures only the already-imported public entry points, not cold imports,
    # real downloads or installation. The fixture is 49 tiny local archives.
    started = time.monotonic()
    manifest = prepare(tmp_path, ["grpc"])
    assert wheelhouse.verify_wheelhouse(wheelhouse_dir=tmp_path, lock_file=LOCK,
                                      features=["grpc"]) == manifest
    assert time.monotonic() - started < 5.0, "tiny local roundtrip exhausted verification budget"
