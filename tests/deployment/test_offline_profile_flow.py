"""Real shell and verification gates; pip/native installation steps are recorded only."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from dsnnml.service import wheelhouse
from tests.service.test_wheel_archive import write_wheel

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Native POSIX offline profile orchestration")
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def offline_flow(tmp_path):
    source = tmp_path / "trusted source"
    paths = [
        "scripts/verify_wheelhouse_bootstrap.py",
        "deployment/docker/verify-offline-wheelhouse.sh",
        "deployment/docker/Dockerfile.offline",
        "deployment/docker/requirements-service-py38.lock",
        "deployment/docker/requirements-grpc-py38.lock",
        "deployment/docker/requirements-fmu-py38.lock",
        "deployment/docker/requirements-optuna-py38.lock",
        "deployment/docker/requirements-s3-py38.lock",
        "dsnnml/service/wheelhouse.py", "dsnnml/service/wheelhouse_profiles.py",
        "dsnnml/service/wheelhouse_verify_cli.py", "dsnnml/service/wheel_archive.py",
        "dsnnml/service/wheel_dependencies.py",
    ]
    for name in paths:
        target = source / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    (source / "pyproject.toml").write_text("# fixture only\n", encoding="utf-8")
    (source / "dsnnml/__init__.py").write_text("# fixture only\n", encoding="utf-8")
    (source / "dsnnml/service/__init__.py").write_text("# fixture only\n", encoding="utf-8")
    binaries = tmp_path / "bin"
    binaries.mkdir()
    recorder = binaries / "python"
    recorder.write_text("#!" + sys.executable + "\n" + '''import json, os, sys
args = sys.argv[1:]
with open(os.environ["DSNNML_TEST_COMMAND_LOG"], "a", encoding="utf-8") as stream:
    stream.write(json.dumps(args) + "\\n")
if os.path.basename(sys.argv[0]) in {"groupadd", "useradd"}:
    sys.exit(0)  # Never create host accounts in a command-flow test.
if args and args[0].endswith("verify_wheelhouse_bootstrap.py"):
    os.execv(sys.executable, [sys.executable, "-I", "-S", *args])
if args[:2] == ["-m", "dsnnml.service.wheelhouse_verify_cli"]:
    os.execv(sys.executable, [sys.executable, *args])
if os.environ.get("DSNNML_TEST_INSTALL_FAIL") == "grpc" and args[:3] == ["-m", "pip", "install"]:
    if any(value.endswith("requirements-grpc-py38.lock") for value in args):
        sys.exit(17)
if args[:2] == ["-m", "pip"] or args[:1] == ["-c"]:
    sys.exit(0)  # Record external installation/import checks; never execute them.
if args and args[0].endswith("verify_native_imports.py"):
    sys.exit(0)
raise SystemExit("unexpected Python invocation")
''', encoding="utf-8")
    recorder.chmod(0o755)
    for name in ("groupadd", "useradd"):
        shutil.copyfile(recorder, binaries / name)
        (binaries / name).chmod(0o755)
    log = tmp_path / "commands.jsonl"
    environment = dict(os.environ, PATH=str(binaries) + os.pathsep + os.environ["PATH"],
                       DSNNML_TEST_COMMAND_LOG=str(log), PYTHONDONTWRITEBYTECODE="1")

    def run(features, extra_args=None, fault=None, mode="shell"):
        output = tmp_path / "wheel files"
        output.mkdir()
        lock = source / "deployment/docker/requirements-service-py38.lock"
        expected = wheelhouse.expected_distributions(lock, features=features)
        for name, version in expected.items():
            write_wheel(output / (name.replace("-", "_") + "-" + version + "-py3-none-any.whl"), name, version)
        manifest = wheelhouse.build_wheelhouse_manifest(output_dir=output, lock_file=lock,
                                                       expected=expected, features=features)
        path = output / wheelhouse.MANIFEST_NAME
        if fault == "dependency-conflict":
            distribution, version, dependency = ("botocore", "1.37.38", "urllib3>=2") if "s3" in features else (
                "grpcio-tools", "1.70.0", "protobuf>=99")
            target = output / (distribution.replace("-", "_") + "-" + version + "-py3-none-any.whl")
            write_wheel(target, distribution, version, requires_dist=[dependency])
            for item in manifest["files"]:
                if item["filename"] == target.name:
                    item.update(sha256=wheelhouse.file_sha256(target), size_bytes=target.stat().st_size)
            digest = hashlib.sha256()
            for item in manifest["files"]:
                digest.update((item["sha256"] + "  " + item["filename"] + "\n").encode())
            manifest["aggregate_sha256"] = "sha256:" + digest.hexdigest()
        if fault == "downgrade":
            manifest["schema_version"] = "3.1"
        if fault == "version":
            next(item for item in manifest["files"] if item["distribution"] == "boto3")["version"] = "1.37.37"
        wheelhouse.write_new_manifest(path, manifest)
        reviewed = wheelhouse.file_sha256(path)
        if fault == "manifest-bytes":
            path.write_bytes(path.read_bytes() + b" ")
        wheel_name = "boto3-1.37.38-py3-none-any.whl" if "s3" in features else "grpcio-1.70.0-py3-none-any.whl"
        if fault == "wheel-bytes":
            (output / wheel_name).write_bytes(b"corrupt")
        if fault == "missing-wheel":
            (output / wheel_name).unlink()
        if fault == "lock-bytes":
            feature_lock = lock.with_name("requirements-s3-py38.lock")
            feature_lock.write_bytes(feature_lock.read_bytes() + b"\n# changed identity\n")
        args = [arg for feature in features for arg in ("--feature", feature)] if extra_args is None else extra_args
        if fault == "install-failure":
            environment["DSNNML_TEST_INSTALL_FAIL"] = "grpc"
        command = ["sh", str(source / "deployment/docker/verify-offline-wheelhouse.sh"),
                   str(output), str(source), reviewed, *args]
        if mode == "docker":
            import shlex
            dockerfile = (source / "deployment/docker/Dockerfile.offline").read_text(encoding="utf-8")
            # Execute the real RUN body, not a reimplementation. BuildKit mount
            # wiring is covered separately; this does not build a Docker image.
            body = dockerfile.split("RUN --mount=from=wheelhouse,source=.,target=/wheelhouse,readonly \\\n", 1)[1]
            body = body.split("\n\nUSER ", 1)[0].replace("\\\n", " ")
            body = re.sub(r"/wheelhouse(?=/|\s|$)", lambda match: shlex.quote(str(output)), body)
            environment.update(WHEELHOUSE_MANIFEST_SHA256=reviewed,
                               WHEELHOUSE_FEATURES=" ".join(features if extra_args is None else extra_args))
            command = ["sh", "-eu", "-c", body]
        result = subprocess.run(command, cwd=str(source), env=environment,
                                capture_output=True, text=True, timeout=30)
        calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
        return result, calls

    return run


@pytest.mark.parametrize("features", [["s3"], ["grpc", "s3"], ["optuna", "s3"], ["grpc", "optuna", "s3"],
    [], ["grpc"], ["fmu"], ["optuna"],
    ["grpc", "fmu"], ["optuna", "grpc"], ["fmu", "optuna"], ["optuna", "grpc", "fmu"]])
def test_offline_shell_installs_only_the_explicit_profile_locks(offline_flow, features):
    result, calls = offline_flow(features)
    assert result.returncode == 0, result.stderr
    for call in calls:
        if "verify_wheelhouse_bootstrap.py" in call[0] or "dsnnml.service.wheelhouse_verify_cli" in call:
            if features:
                assert call[-2 * len(features):] == [arg for feature in features for arg in ("--feature", feature)]
            else:
                assert "--feature" not in call
    installs = [call for call in calls if call[:3] == ["-m", "pip", "install"]]
    assert all("--no-index" in call for call in installs)
    locks = [call[index + 1] for call in installs for index, value in enumerate(call) if value == "--requirement"]
    assert sorted(Path(value).name for value in locks) == sorted(
        ["requirements-service-py38.lock"] + ["requirements-" + feature + "-py38.lock" for feature in features])


@pytest.mark.parametrize("args", [
    ["--feature", "unknown"], ["--feature", "s3"], ["--feature", "grpc", "--feature", "grpc"],
    ["--manifest", "unreviewed.json"], ["--lock-file", "other.lock"],
    ["--expected-manifest-sha256", "sha256:" + "0" * 64], ["--feature"],
    ["--feature", "../../outside"], [],
])
def test_offline_shell_rejects_unknown_or_overriding_input_before_pip(offline_flow, args):
    result, calls = offline_flow(["grpc"], extra_args=args)
    assert result.returncode != 0
    assert not any(call[:2] == ["-m", "pip"] for call in calls)


@pytest.mark.parametrize("mode", ["shell", "docker"])
@pytest.mark.parametrize("fault", ["manifest-bytes", "wheel-bytes", "dependency-conflict"])
def test_offline_gates_prevent_runtime_install_on_invalid_delivery(offline_flow, fault, mode):
    result, calls = offline_flow(["grpc"], fault=fault, mode=mode)
    assert result.returncode != 0
    installs = [call for call in calls if call[:3] == ["-m", "pip", "install"]]
    if fault == "dependency-conflict":
        assert "dependency version conflict" in result.stderr
        assert len(installs) == 1 and "packaging==26.2" in installs[0]
    else:
        assert installs == []


@pytest.mark.parametrize("features", [["s3"], ["grpc", "s3"], ["optuna", "s3"], ["grpc", "optuna", "s3"],
    [], ["grpc"], ["fmu"], ["optuna"],
    ["grpc", "fmu"], ["optuna", "grpc"], ["fmu", "optuna"], ["optuna", "grpc", "fmu"]])
def test_offline_docker_threads_selection_through_gates_and_installation(offline_flow, features):
    result, calls = offline_flow(features, mode="docker")
    assert result.returncode == 0, result.stderr
    installs = [call for call in calls if call[:3] == ["-m", "pip", "install"]]
    assert all("--no-index" in call for call in installs)
    locks = [call[index + 1] for call in installs for index, value in enumerate(call) if value == "--requirement"]
    assert sorted(Path(value).name for value in locks) == sorted(
        ["requirements-service-py38.lock"] + ["requirements-" + feature + "-py38.lock" for feature in features])


@pytest.mark.parametrize("values", [[], ["unknown"], ["s3"], ["grpc", "grpc"], ["../grpc"],
    ["--manifest", "unreviewed"], ["grpc;", "exit", "0"], ["$(touch", "outside)"], ["*"]])
def test_offline_docker_rejects_unapproved_selection_before_pip(offline_flow, values):
    result, calls = offline_flow(["grpc"], extra_args=values, mode="docker")
    assert result.returncode != 0
    assert not any(call[:2] == ["-m", "pip"] for call in calls)


@pytest.mark.parametrize("mode", ["shell", "docker"])
def test_profile_install_failure_stops_remaining_steps(offline_flow, mode):
    result, calls = offline_flow(["grpc", "fmu"], fault="install-failure", mode=mode)
    assert result.returncode != 0
    assert calls[-1][:3] == ["-m", "pip", "install"]
    assert calls[-1][-1].endswith("requirements-grpc-py38.lock")
    assert not any("pip" in call and "check" in call for call in calls)


@pytest.mark.parametrize("mode", ["shell", "docker"])
def test_installation_never_expands_the_verified_dependency_set(offline_flow, mode):
    result, calls = offline_flow(["grpc", "fmu", "optuna"], mode=mode)
    assert result.returncode == 0, result.stderr
    installs = [call for call in calls if call[:3] == ["-m", "pip", "install"]]
    assert installs
    assert all("--no-index" in call and "--no-deps" in call for call in installs)


@pytest.mark.parametrize("mode", ["shell", "docker"])
@pytest.mark.parametrize("fault", ["manifest-bytes", "wheel-bytes", "missing-wheel", "lock-bytes", "version", "downgrade", "dependency-conflict"])
def test_s3_command_flow_refuses_invalid_candidates_before_runtime_install(offline_flow, mode, fault):
    result, calls = offline_flow(["s3"], fault=fault, mode=mode)
    assert result.returncode != 0
    installs = [call for call in calls if call[:3] == ["-m", "pip", "install"]]
    if fault == "dependency-conflict":
        assert "dependency version conflict" in result.stderr
        assert len(installs) == 1 and "packaging==26.2" in installs[0]
    else:
        assert installs == []


@pytest.mark.parametrize("mode", ["shell", "docker"])
@pytest.mark.parametrize("selected", [[], ["grpc"], ["s3", "s3"], ["fmu", "s3"]])
def test_s3_selection_is_required_and_fmu_is_not_admitted(offline_flow, mode, selected):
    args = selected if mode == "docker" else [value for item in selected for value in ("--feature", item)]
    result, calls = offline_flow(["s3"], extra_args=args, mode=mode)
    assert result.returncode != 0
    assert not any(call[:2] == ["-m", "pip"] for call in calls)
