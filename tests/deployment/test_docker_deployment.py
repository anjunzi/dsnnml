from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = ROOT / "deployment" / "docker" / "compose.dsnnml.yaml"
DOCKERFILE = ROOT / "deployment" / "docker" / "Dockerfile"
OFFLINE_DOCKERFILE = ROOT / "deployment" / "docker" / "Dockerfile.offline"
GPU_DOCKERFILE = ROOT / "deployment" / "docker" / "Dockerfile.gpu"
GPU_COMPOSE = ROOT / "deployment" / "docker" / "compose.gpu.yaml"
RUNTIME_LOCK = (
    ROOT / "deployment" / "docker" / "requirements-service-py38.lock"
)
DOCKERIGNORE = ROOT / ".dockerignore"


def test_docker_context_excludes_local_evidence_and_credentials():
    rules = set(DOCKERIGNORE.read_text('utf-8').splitlines())
    assert {'.artifact-work', 'tmp_h[0-9]*_*', '.agents', '.codex', '.aws',
            '**/.env', '**/.env.*', '**/*.pem', '**/*.key'} <= rules


def _compose():
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))


def test_compose_never_mounts_docker_socket():
    assert "/var/run/docker.sock" not in COMPOSE.read_text(encoding="utf-8")


def test_remote_control_is_opt_in_and_not_published_to_host():
    service = _compose()["services"]["remote-control"]

    assert service["profiles"] == ["remote-preview"]
    assert "ports" not in service
    assert service["networks"] == ["remote"]


def test_remote_worker_is_opt_in_and_has_isolation_labels():
    service = _compose()["services"]["remote-worker-cpu"]

    assert service["profiles"] == ["remote-preview"]
    assert service["labels"] == {
        "com.dsnnml.project": "dsnnml",
        "com.dsnnml.role": "remote-worker",
        "com.dsnnml.worker-id": "${DSNNML_WORKER_ID:?Set a unique Worker ID}",
    }
    assert "ports" not in service


def test_remote_and_core_networks_are_internal():
    networks = _compose()["networks"]

    assert networks["core"]["internal"] is True
    assert networks["remote"]["internal"] is True
    assert networks["platform_integration"]["external"] is True


def test_api_has_a_unique_alias_on_the_shared_integration_network():
    networks = _compose()["services"]["api"]["networks"]

    assert networks["core"] == {}
    assert networks["platform_integration"]["aliases"] == ["dsnnml-api"]


def test_services_have_resource_and_privilege_limits():
    for service in _compose()["services"].values():
        assert service["read_only"] is True
        assert service["cap_drop"] == ["ALL"]
        assert service["security_opt"] == ["no-new-privileges:true"]
        assert service["pids_limit"] == 512
        assert "cpus" in service
        assert "mem_limit" in service


def test_production_image_is_required_explicitly():
    assert _compose()["x-service-security"]["image"] == (
        "${DSNNML_IMAGE:?Set DSNNML_IMAGE to an immutable image digest}"
    )


def test_cpu_image_requires_a_dedicated_pytorch_index_and_rejects_cuda():
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")

    assert "ARG PYPI_INDEX_URL" in dockerfile
    assert "ARG PYTORCH_CPU_INDEX_URL" in dockerfile
    assert '--index-url "${PYTORCH_CPU_INDEX_URL}"' in dockerfile
    assert "--no-build-isolation --no-deps" in dockerfile
    assert "python -m pip check" in dockerfile
    assert "assert torch.version.cuda is None" in dockerfile


def test_gpu_image_is_separate_and_requires_cuda_pytorch_index():
    dockerfile = GPU_DOCKERFILE.read_text(encoding="utf-8")

    assert "ARG CUDA_PYTHON_BASE_IMAGE" in dockerfile
    assert "ARG PYTORCH_CUDA_INDEX_URL" in dockerfile
    assert '--index-url "${PYTORCH_CUDA_INDEX_URL}"' in dockerfile
    assert "torch==${PYTORCH_VERSION}" in dockerfile
    assert "2.4.1+cu121" in dockerfile
    assert "torch.version.cuda == '12.1'" in dockerfile
    assert "CUDA 13.2" not in dockerfile
    assert "assert torch.version.cuda is None" not in dockerfile


def test_gpu_compose_reserves_one_nvidia_device_without_changing_cpu_compose():
    override = yaml.safe_load(GPU_COMPOSE.read_text(encoding="utf-8"))
    assert override["services"]["api"]["image"] == (
        "${DSNNML_GPU_IMAGE:?Set DSNNML_GPU_IMAGE to an immutable CUDA image digest}"
    )
    reservation = override["services"]["api"]["deploy"]["resources"][
        "reservations"
    ]["devices"][0]

    assert reservation == {
        "driver": "nvidia",
        "count": 1,
        "capabilities": ["gpu"],
    }
    assert "CUDA_VISIBLE_DEVICES" in override["services"]["api"]["environment"]
    assert "devices" not in _compose()["services"]["api"].get("deploy", {})
    cpu_resources = _compose()["services"]["api"].get("deploy", {}).get("resources", {})
    assert "devices" not in cpu_resources.get("reservations", {})


def test_offline_image_uses_reviewed_read_only_wheelhouse_without_indexes():
    dockerfile = OFFLINE_DOCKERFILE.read_text(encoding="utf-8")

    assert "--mount=from=wheelhouse" in dockerfile
    assert "target=/wheelhouse,readonly" in dockerfile
    assert "WHEELHOUSE_MANIFEST_SHA256" in dockerfile
    assert "verify_wheelhouse_bootstrap.py" in dockerfile
    assert "wheelhouse_verify_cli" in dockerfile
    assert dockerfile.count("--no-index") >= 4
    assert "PYPI_INDEX_URL" not in dockerfile
    assert "PYTORCH_CPU_INDEX_URL" not in dockerfile
    assert "COPY --from=wheelhouse" not in dockerfile
    assert "# syntax=" not in dockerfile
    assert "assert torch.version.cuda is None" in dockerfile


def test_offline_image_checks_native_imports_after_installation_fail_closed():
    dockerfile = OFFLINE_DOCKERFILE.read_text(encoding="utf-8")
    gate = "&& python scripts/verify_native_imports.py --timeout-seconds 20"
    assert dockerfile.count(gate) == 1
    assert dockerfile.index("&& python -m pip check") < dockerfile.index(gate)
    assert dockerfile.index(gate) < dockerfile.index("&& groupadd")
    assert dockerfile.index("COPY . /opt/dsnnml") < dockerfile.index(gate)
    assert "||" not in dockerfile
    assert (ROOT / "scripts/verify_native_imports.py").is_file()


def test_docker_context_excludes_local_and_generated_artifacts():
    ignored = set(DOCKERIGNORE.read_text(encoding="utf-8").splitlines())

    assert {".git", ".venv*", ".codex-tmp", "outputs", "jobs", "*.sqlite3"} <= ignored


def test_python_38_service_runtime_lock_is_exact_and_excludes_torch():
    requirements = [
        line.strip()
        for line in RUNTIME_LOCK.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    normalized_names = {
        requirement.split("==", 1)[0].lower().replace("_", "-")
        for requirement in requirements
    }

    assert all(requirement.count("==") == 1 for requirement in requirements)
    assert len(normalized_names) == len(requirements)
    assert "torch" not in normalized_names
    assert "dsnnml" not in normalized_names
    assert {
        "cryptography",
        "fastapi",
        "httpx",
        "numpy",
        "onnx",
        "onnxruntime",
        "pandas",
        "pyarrow",
        "pyyaml",
        "scipy",
        "uvicorn",
    } <= normalized_names


def test_offline_wheelhouse_verifier_forbids_index_resolution():
    script = (DOCKERFILE.parent / "verify-offline-wheelhouse.sh").read_text(
        encoding="utf-8"
    )

    assert "set -eu" in script
    assert script.count("--no-index") == 4
    assert "--no-build-isolation" in script
    assert "--no-deps" in script
    assert "mktemp -d" in script
    assert 'cp -R "${source_dir}/dsnnml"' in script
    assert "pip check" in script
    assert 'torch.__version__ == "2.4.1+cpu"' in script
    assert "torch.version.cuda is None" in script


def test_offline_shell_checks_reviewed_manifest_before_any_installation():
    script = (DOCKERFILE.parent / "verify-offline-wheelhouse.sh").read_text(encoding="utf-8")
    assert '${3:?"reviewed manifest SHA-256 is required' in script
    gate = 'python "${source_dir}/scripts/verify_wheelhouse_bootstrap.py"'
    assert script.count(gate) == 1
    assert script.index(gate) < script.index("python -m pip install")
    assert '--expected-manifest-sha256 "${manifest_sha256}"' in script
    assert '--manifest "${wheelhouse_dir}/wheelhouse-manifest.json"' in script
    native = 'python "${source_dir}/scripts/verify_native_imports.py" --timeout-seconds 20'
    assert script.index("python -m pip check") < script.index(native)
    assert "||" not in script


def test_offline_shell_checks_target_tags_before_runtime_installation():
    script = (DOCKERFILE.parent / "verify-offline-wheelhouse.sh").read_text(encoding="utf-8")
    bootstrap = script.index('python "${source_dir}/scripts/verify_wheelhouse_bootstrap.py"')
    packaging = script.index('"packaging==26.2"')
    tags = script.index("python -m dsnnml.service.wheelhouse_verify_cli")
    runtime = script.index('"torch==2.4.1+cpu"')
    assert bootstrap < packaging < tags < runtime
    assert 'cd "${source_dir}"' in script
    assert 'wheelhouse_dir=$(cd "${wheelhouse_dir}" && pwd -P)' in script
