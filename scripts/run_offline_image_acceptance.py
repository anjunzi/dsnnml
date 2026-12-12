"""Bounded offline image checks; mounts only tests/tools, never application code.

Host: python -m scripts.run_offline_image_acceptance --suite grpc --image TAG
      --pytest-site-packages PATH --output-dir NEW_DIRECTORY
pytest and its pure-Python dependencies are copied from an existing environment.
No downloads, installation, image changes, publishing or production approval.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

GRPC = [
    "tests/inference/test_registry_grpc_restart.py",
    "tests/inference/test_transition_uncommitted_crash.py",
    "tests/inference/test_transition_commit_crash.py",
    "tests/inference/test_persistent_transition_grpc.py",
    "tests/inference/test_transition_grpc.py",
]
GPU = [
    "tests/service/test_cnn_resume.py::test_cnn_cuda_resume_restores_selected_device_rng_and_adam",
    "tests/service/test_cnn_batch_resume.py::test_cuda_batch_resume_is_exact",
    "tests/service/test_cnn_batch_resume.py::test_independent_process_hard_exit_recovery_and_http[cuda:0]",
    "tests/service/test_anomaly_resume.py::test_cuda_resume_restores_adam_and_rng_and_delivers_portable_model",
    "tests/service/test_gnn_candidate_resume.py::test_persisted_complete_epoch_matches_uninterrupted_dropout_training[sage-cuda:0]",
    "tests/service/test_gnn_candidate_resume.py::test_persisted_complete_epoch_matches_uninterrupted_dropout_training[gat-cuda:0]",
    "tests/training/test_temporal_candidate_resume.py::test_complete_epoch_recovery_matches_uninterrupted[0.2-cuda:0]",
    "tests/service/test_cnn_resume_api.py::test_retry_prefers_its_declared_source_over_newer_indexed_cnn_epoch[cuda:0]",
    "tests/service/test_anomaly_resume_api.py::test_retry_prefers_its_own_epoch_source_over_a_newer_global_candidate[cuda:0]",
    "tests/deployment/test_image_gpu_recovery.py",
]
CPU = [
    "tests/service/test_cnn_resume_api.py::test_retry_prefers_its_declared_source_over_newer_indexed_cnn_epoch[cpu]",
    "tests/service/test_anomaly_resume_api.py::test_retry_prefers_its_own_epoch_source_over_a_newer_global_candidate[cpu]",
    "tests/service/test_ordinary_recovery_admission.py::test_durable_authority_faults_and_multigeneration_http[cpu]",
    "tests/service/test_ordinary_recovery_admission.py::test_old_unenrolled_failure_cannot_acquire_default_service_authority[cpu]",
    "tests/service/test_ordinary_service_exit_api.py::test_service_exit_stops_ordinary_node_and_restores_committed_progress[delivery-cpu-thread]",
    "tests/service/test_ordinary_service_exit_api.py::test_service_exit_stops_ordinary_node_and_restores_committed_progress[delivery-cpu-process]",
]


def stop_selections(device):
    prefix = "tests/service/test_ordinary_recovery_admission.py::"
    choices = [prefix + name + "[" + device + "]" for name in (
        "test_durable_authority_faults_and_multigeneration_http",
        "test_queued_authority_change_refuses_before_node_execution",
        "test_old_unenrolled_failure_cannot_acquire_default_service_authority")]
    choices += [prefix + "test_unresolved_launch_intent_never_qualifies_recovery["
                + device + "-" + point + "-" + mode + "]"
                for point in ("before-start", "before-bind") for mode in ("thread", "process")]
    choices += ["tests/service/test_ordinary_service_exit_api.py::"
                "test_service_exit_stops_ordinary_node_and_restores_committed_progress["
                + window + "-" + device + "-" + mode + "]"
                for window in ("delivery", "epoch") for mode in ("thread", "process")]
    return choices


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*"))
            if p.is_file() and "__pycache__" not in p.parts}


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)


def inside(suite):
    import dsnnml
    import torch
    import pytest
    assert sys.version_info[:2] == (3, 8)
    assert os.getuid() == 10001
    assert set(os.listdir("/sys/class/net")) == {"lo"}
    assert Path(dsnnml.__file__).resolve() == Path("/opt/dsnnml/dsnnml/__init__.py")
    assert os.environ["GRPC_ENABLE_FORK_SUPPORT"] == "0"
    before = manifest(Path("/opt/dsnnml/dsnnml"))
    torch.set_num_threads(1)
    if suite in ("gpu", "gpu-stop"):
        assert torch.cuda.is_available() and torch.__version__ == "2.4.1+cu121"
        torch.cuda.set_device(0)
    selected = {"grpc": GRPC, "gpu": GPU, "cpu": CPU,
                "gpu-stop": stop_selections("cuda:0"), "cpu-stop": stop_selections("cpu"),
                "linux-fence": ["tests/service/test_restart_stop_fence_api.py"]}[suite]
    code = pytest.main(selected + ["-q", "-p", "no:cacheprovider", "--tb=short",
        "--basetemp=/evidence/work", "--junitxml=/evidence/junit.xml"])
    after = manifest(Path("/opt/dsnnml/dsnnml"))
    write(Path("/evidence/runtime.json"), dict(exit_code=code, python=sys.version,
        torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0) if suite in ("gpu", "gpu-stop") else None,
        selected=selected, application_sha256=before, unchanged=before == after,
        application_origin=dsnnml.__file__, network="none", production_approved=False))
    return int(code) if before == after else 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("grpc", "gpu", "cpu", "gpu-stop", "cpu-stop", "linux-fence"), required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--pytest-site-packages", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    name = "dsnnml-image-qa-" + uuid.uuid4().hex[:10]
    harness = output / "harness"
    harness.mkdir()
    vendor = harness / "vendor"
    vendor.mkdir()
    shutil.copy2(args.pytest_site_packages / "py.py", vendor / "py.py")
    # No application dependency overlay; these are the missing test harness only.
    for package in ("pytest", "_pytest", "pluggy", "iniconfig", "tomli", "exceptiongroup"):
        shutil.copytree(args.pytest_site_packages / package, vendor / package,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for entry in args.pytest_site_packages.glob("*.dist-info"):
        if entry.name.split("-")[0] in {"pytest", "pluggy", "iniconfig", "tomli", "exceptiongroup"}:
            shutil.copytree(entry, vendor / entry.name)
    shutil.copytree(root / "tests", harness / "tests",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy2(__file__, harness / "run.py")
    write(output / "harness-sha256.json", manifest(harness))
    inspect = json.loads(subprocess.check_output(["docker", "image", "inspect", args.image], text=True))[0]
    write(output / "image.json", dict(id=inspect["Id"], tag=args.image,
        architecture=inspect["Architecture"], os=inspect["Os"]))
    command = ["docker", "run", "--name", name, "--pull=never", "--network=none",
        "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges:true",
        "--pids-limit=512", "--cpus=2", "--memory=6g", "--user=10001:10001",
        "--tmpfs=/tmp:rw,size=1g,mode=1777", "--workdir=/opt/dsnnml",
        "--mount", "type=bind,source=" + str(output) + ",target=/evidence",
        "--mount", "type=bind,source=" + str(harness) + ",target=/qa,readonly",
        "--mount", "type=bind,source=" + str(harness / "tests") + ",target=/opt/dsnnml/tests,readonly"]
    if args.suite in ("gpu", "gpu-stop"):
        command += ["--gpus=all"]
    for key, value in {
        "PYTHONPATH": "/opt/dsnnml:/qa/vendor", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "GRPC_ENABLE_FORK_SUPPORT": "0",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    }.items():
        command += ["-e", key + "=" + value]
    command += ["--entrypoint=python", inspect["Id"], "/qa/run.py", "--inside", args.suite]
    write(output / "command.json", command)
    print(str(output), flush=True)
    try:
        with (output / "stdout.log").open("xb") as out, (output / "stderr.log").open("xb") as err:
            result = subprocess.run(command, stdout=out, stderr=err, timeout=900)
        counts = dict(tests=0, failures=0, errors=0, skipped=0)
        junit = output / "junit.xml"
        if junit.exists():
            for entry in ET.parse(str(junit)).iter("testsuite"):
                for key in counts:
                    counts[key] += int(entry.get(key, 0))
        runtime = json.loads((output / "runtime.json").read_text("utf-8")) if (output / "runtime.json").exists() else {}
        unchanged = manifest(harness) == json.loads((output / "harness-sha256.json").read_text("utf-8"))
        passed = result.returncode == 0 and counts["tests"] > 0 and not any(counts[k] for k in ("failures", "errors", "skipped")) and unchanged and runtime.get("unchanged") is True
        write(output / "verification.json", dict(passed=passed, suite=args.suite,
            image_id=inspect["Id"], counts=counts, harness_unchanged=unchanged,
            application_unchanged=runtime.get("unchanged"), production_approved=False))
        print(json.dumps(dict(passed=passed, counts=counts)), flush=True)
        return 0 if passed else 1
    finally:
        # Only this unique test-owned container. Keep its logs/files and stopped container.
        subprocess.run(["docker", "stop", "--time", "15", name], capture_output=True, timeout=30)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--inside":
        raise SystemExit(inside(sys.argv[2]))
    raise SystemExit(main())
