"""Optional delivery profiles through the existing prepare/verify interfaces.

The external pip process is replaced with local, valid wheel archives. Nothing
is downloaded, installed, or executed from these deliberately synthetic wheels.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from dsnnml.service import wheelhouse, wheelhouse_cli, wheelhouse_verify_cli
from scripts import verify_wheelhouse_bootstrap as bootstrap
from tests.contracts.test_file_contracts import _validate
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
    assert manifest["schema_version"] == "3.1"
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


def test_explicit_s3_roundtrip_uses_separate_contract_and_existing_pins(tmp_path, local_packages):
    manifest = prepare(tmp_path, ["s3", "optuna", "grpc"])
    assert manifest["schema_version"] == "3.2"
    assert manifest["file_count"] == 64
    assert manifest["inputs"]["features"] == ["grpc", "optuna", "s3"]
    versions = {item["distribution"]: item["version"] for item in manifest["files"]}
    assert versions["boto3"] == versions["botocore"] == "1.37.38"
    assert versions["python-dateutil"] == "2.9.0.post0"
    assert versions["six"] == "1.17.0"
    assert wheelhouse.verify_wheelhouse(wheelhouse_dir=tmp_path, lock_file=LOCK,
                                      features=["grpc", "s3", "optuna"]) == manifest
    path = tmp_path / wheelhouse.MANIFEST_NAME
    assert bootstrap.verify_bootstrap(wheelhouse_dir=tmp_path, manifest_path=path,
        lock_file=LOCK, expected_manifest_sha256=wheelhouse.file_sha256(path),
        features=["s3", "grpc", "optuna"]) == manifest
    assert len(local_packages) == 2


@pytest.mark.parametrize("features,count", [
    ([], 47), (["fmu"], 53), (["optuna"], 57), (["fmu", "grpc"], 55),
    (["optuna", "grpc"], 59), (["fmu", "optuna"], 63),
    (["optuna", "grpc", "fmu"], 65),
])
def test_profiles_are_additive_and_selection_is_canonical(tmp_path, local_packages, features, count):
    manifest = prepare(tmp_path, features)
    assert manifest["file_count"] == count
    assert manifest["schema_version"] == ("3.1" if features else "3.0")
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


def test_python38_marker_cannot_hide_a_required_dependency(tmp_path, local_packages, wheel_metadata):
    wheel_metadata["grpcio-tools"] = {
        "requires_dist": ['missing-for-python38; python_version >= "3.8"']}
    with pytest.raises(ValueError, match="missing dependency.*missing-for-python38"):
        prepare(tmp_path, ["grpc"])
    assert not (tmp_path / wheelhouse.MANIFEST_NAME).exists()


@pytest.mark.parametrize("headers,message", [
    ({"requires_dist": ["protobuf>=6"]}, "dependency version conflict"),
    ({"requires_dist": ["protobuf @ https://unapproved.invalid/p.whl"]}, "direct URL"),
    ({"requires_python": ">=3.13"}, "Requires-Python"),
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
        'windows-only; sys_platform == "win32"', 'future-only; python_version >= "3.13"',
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


@pytest.mark.parametrize("features", [["grpc", "fmu"], ["grpc", "optuna", "s3"]])
def test_cli_explicit_feature_roundtrip(tmp_path, local_packages, capsys, features):
    args = [value for feature in features for value in ("--feature", feature)]
    assert wheelhouse_cli.main([
        "--output-dir", str(tmp_path), "--lock-file", str(LOCK),
        "--index-url", "https://reviewed.example/simple",
        "--pytorch-cpu-index-url", "https://cpu.example/simple",
        *args,
    ]) == 0
    assert wheelhouse_verify_cli.main([
        "--wheelhouse-dir", str(tmp_path), "--lock-file", str(LOCK),
        *args,
    ]) == 0
    path = tmp_path / wheelhouse.MANIFEST_NAME
    assert bootstrap.main([
        "--wheelhouse-dir", str(tmp_path), "--lock-file", str(LOCK),
        "--manifest", str(path), "--expected-manifest-sha256", wheelhouse.file_sha256(path),
        *args,
    ]) == 0
    assert len(local_packages) == 2


@pytest.mark.parametrize("features", [["grpc", "grpc"], ["unknown"], ["s3", "s3"],
    ["s3", "fmu"], ["../grpc"], "grpc", None, [1]])
def test_invalid_selection_is_rejected_before_pip(tmp_path, local_packages, features):
    with pytest.raises(ValueError):
        prepare(tmp_path, features)
    assert local_packages == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("entry", ["prepare", "verify", "bootstrap"])
def test_unknown_profile_is_rejected_before_touching_output(
        tmp_path, local_packages, capsys, entry):
    output = tmp_path / "must-not-exist"
    common = ["--lock-file", str(LOCK), "--feature", "unapproved"]
    if entry == "prepare":
        function = wheelhouse_cli.main
        args = ["--output-dir", str(output), "--index-url", "https://reviewed.invalid/simple",
                "--pytorch-cpu-index-url", "https://cpu.invalid/simple", *common]
    elif entry == "verify":
        function = wheelhouse_verify_cli.main
        args = ["--wheelhouse-dir", str(output), *common]
    else:
        function = bootstrap.main
        args = ["--wheelhouse-dir", str(output), "--manifest", str(output / "missing.json"),
                "--expected-manifest-sha256", "sha256:" + "0" * 64, *common]
    with pytest.raises(SystemExit) as error:
        function(args)
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "invalid choice" in message and "'unapproved'" in message
    assert local_packages == [] and not output.exists()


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
@pytest.mark.parametrize("feature,count", [("grpc", 49), ("s3", 52)])
def test_bootstrap_runs_without_site_packages(tmp_path, local_packages, monkeypatch, feature, count):
    prepare(tmp_path, [feature])
    monkeypatch.undo()  # Restore the real external process launcher and host.
    path = tmp_path / wheelhouse.MANIFEST_NAME
    result = subprocess.run([
        sys.executable, "-I", "-S", str(LOCK.parents[2] / "scripts/verify_wheelhouse_bootstrap.py"),
        "--wheelhouse-dir", str(tmp_path), "--lock-file", str(LOCK),
        "--manifest", str(path), "--expected-manifest-sha256", wheelhouse.file_sha256(path),
        "--feature", feature,
    ], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["file_count"] == count


@pytest.mark.parametrize("features,count", [(["s3"], 52), (["grpc", "s3"], 54),
    (["optuna", "s3"], 62), (["grpc", "optuna", "s3"], 64)])
def test_s3_manifest_schema_and_old_contract_separation(tmp_path, local_packages, features, count):
    manifest = prepare(tmp_path, features)
    assert manifest["file_count"] == count
    root = LOCK.parents[2] / "contracts"
    schema = json.loads((root / "python-wheelhouse-s3-manifest.schema.json").read_text("utf-8"))
    _validate(schema, manifest)
    for old_name in ("python-wheelhouse-manifest.schema.json", "python-wheelhouse-profiles-manifest.schema.json"):
        with pytest.raises(AssertionError):
            _validate(json.loads((root / old_name).read_text("utf-8")), manifest)
    manifest["inputs"]["features"] = ["fmu", "s3"]
    with pytest.raises(AssertionError):
        _validate(schema, manifest)


@pytest.mark.parametrize("fault", ["missing-wheel", "wheel-bytes", "manifest-bytes", "lock-bytes",
    "version", "downgrade", "selection", "missing-lock", "base-conflict"])
def test_s3_rejects_damaged_or_misbound_inputs(tmp_path, local_packages, fault):
    lock_dir = tmp_path / "locks"
    lock_dir.mkdir()
    lock = lock_dir / LOCK.name
    lock.write_bytes(LOCK.read_bytes())
    feature = lock.with_name("requirements-s3-py38.lock")
    feature.write_bytes(LOCK.with_name(feature.name).read_bytes())
    output = tmp_path / "wheels"
    output.mkdir()
    if fault in {"base-conflict", "missing-lock"}:
        if fault == "base-conflict":
            feature.write_text("boto3==1.37.38\nsix==1.17.0\n", encoding="utf-8")
        else:
            feature.unlink()
        with pytest.raises(ValueError):
            prepare(output, ["s3"], lock)
        assert local_packages == []
        return
    manifest = prepare(output, ["s3"], lock)
    path = output / wheelhouse.MANIFEST_NAME
    reviewed = wheelhouse.file_sha256(path)
    wheel = output / "boto3-1.37.38-py3-none-any.whl"
    if fault == "missing-wheel":
        wheel.unlink()
    elif fault == "wheel-bytes":
        wheel.write_bytes(b"corrupt")
    elif fault == "manifest-bytes":
        path.write_bytes(path.read_bytes() + b" ")
    elif fault == "lock-bytes":
        feature.write_bytes(feature.read_bytes() + b"\n# different identity\n")
    else:
        if fault == "downgrade":
            manifest["schema_version"] = "3.1"
        elif fault == "selection":
            manifest["inputs"]["features"] = ["grpc"]
        else:
            next(item for item in manifest["files"] if item["distribution"] == "boto3")["version"] = "1.37.37"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        reviewed = wheelhouse.file_sha256(path)  # A fresh pin cannot excuse an invalid contract.
    if fault != "manifest-bytes":  # Semantic verifier accepts insignificant JSON whitespace.
        with pytest.raises(ValueError):
            wheelhouse.verify_wheelhouse(wheelhouse_dir=output, lock_file=lock, features=["s3"])
    with pytest.raises(ValueError):
        bootstrap.verify_bootstrap(wheelhouse_dir=output, manifest_path=path, lock_file=lock,
            expected_manifest_sha256=reviewed, features=["s3"])
    assert len(local_packages) == 2


@pytest.mark.parametrize("dependency", ["urllib3>=2", "absent-s3-dependency>=1"])
def test_s3_metadata_closure_is_not_bypassed(tmp_path, local_packages, wheel_metadata, dependency):
    wheel_metadata["botocore"] = {"requires_dist": [dependency]}
    with pytest.raises(ValueError, match="dependency"):
        prepare(tmp_path, ["s3"])
    assert not (tmp_path / wheelhouse.MANIFEST_NAME).exists()


def test_small_profile_roundtrip_stays_within_local_verification_budget(tmp_path, local_packages):
    # Measures only the already-imported public entry points, not cold imports,
    # real downloads or installation. The fixture is 49 tiny local archives.
    started = time.monotonic()
    manifest = prepare(tmp_path, ["grpc"])
    assert wheelhouse.verify_wheelhouse(wheelhouse_dir=tmp_path, lock_file=LOCK,
                                      features=["grpc"]) == manifest
    assert time.monotonic() - started < 5.0, "tiny local roundtrip exhausted verification budget"
