import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path
from urllib.parse import unquote

import pytest

from scripts.audit_documentation import local_targets
from scripts.build_release_bundle import build_bundle, collect_files

ROOT = Path(__file__).resolve().parents[2]


def test_offline_source_selection_contains_local_guide_targets():
    files = set(collect_files(ROOT))
    selected = files | {parent for path in files for parent in path.parents}
    missing = []
    for path in sorted(files):
        if path.suffix not in {".md", ".html"}:
            continue
        for link in local_targets(path, path.read_text(encoding="utf-8-sig")):
            link = link.strip().strip("<>")
            if link.startswith(("#", "/", "http:", "https:", "mailto:", "javascript:", "data:", "file:")):
                continue
            name = unquote(link.split("#", 1)[0].split("?", 1)[0])
            if name and (path.parent / name).resolve() not in selected:
                missing.append((path.relative_to(ROOT).as_posix(), link))
    assert not missing, missing


def test_benchmark_selection_is_an_exact_document_list(tmp_path):
    root = tmp_path / "source"
    allowed = {"benchmark/README.md", "benchmark/.gitignore", "benchmark/skab/README.md"}
    for name in allowed | {"benchmark/raw/data.csv", "benchmark/skab/runs/report.json",
                           "benchmark/x/README.md", "benchmark/skab/evidence/README.md"}:
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text("synthetic", encoding="utf-8")
    assert {p.relative_to(root).as_posix() for p in collect_files(root)} == allowed
    disguised = root / "benchmark/cifar100/README.md"
    disguised.mkdir(parents=True)
    (disguised / "result.txt").write_text("private", encoding="utf-8")
    with pytest.raises(ValueError, match="regular file"):
        collect_files(root)


@pytest.mark.parametrize("fault", [None, "model_digest", "registry_digest", "missing_source"])
def test_release_rejects_stale_reference_identity_before_output(tmp_path, fault):
    root = tmp_path / "source"
    registry = root / "dsnnml/domain/component_registry.py"
    model = root / "dsnnml/models/probe.py"
    catalog = root / "design/prototype/component-catalog.js"
    for path in (registry, model, catalog):
        path.parent.mkdir(parents=True, exist_ok=True)
    registry.write_bytes(b"# synthetic registry\n")
    model.write_bytes(b"# synthetic model\n")
    value = {
        "source": "dsnnml/domain/component_registry.py",
        "source_sha256": hashlib.sha256(registry.read_bytes()).hexdigest(),
        "items": [{"id": "probe", "source_path": "dsnnml/models/probe.py",
                   "source_sha256": hashlib.sha256(model.read_bytes()).hexdigest()}],
    }
    if fault == "model_digest":
        value["items"][0]["source_sha256"] = "0" * 64
    elif fault == "registry_digest":
        value["source_sha256"] = "0" * 64
    elif fault == "missing_source":
        value["items"][0]["source_path"] = "dsnnml/models/absent.py"
    catalog.write_text(
        "(function(root){ const catalog = " + json.dumps(value)
        + "; if(typeof module !== 'undefined') module.exports=catalog; })(globalThis);\n",
        encoding="utf-8")
    output = tmp_path / "not-created" / "candidate.zip"
    if fault is None:
        build_bundle(root, output)
        assert output.is_file()
    else:
        with pytest.raises(ValueError, match="reference catalog"):
            build_bundle(root, output)
        assert not output.parent.exists()
        existing = tmp_path / "existing.zip"
        existing.write_bytes(b"preserve previous archive")
        with pytest.raises(ValueError, match="reference catalog"):
            build_bundle(root, existing)
        assert existing.read_bytes() == b"preserve previous archive"


@pytest.mark.parametrize("target", ["design/new.zip", "dsnnml/new.zip", "tests/nested/new.zip", "README.md"])
def test_future_output_cannot_pollute_release_inputs(tmp_path, target):
    root = tmp_path / "source"
    root.mkdir()
    with pytest.raises(ValueError, match="outside release input"):
        build_bundle(root, root / target)
    assert list(root.iterdir()) == []


def test_output_cannot_overwrite_existing_source(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    readme = root / "README.md"
    readme.write_bytes(b"preserve this source")
    with pytest.raises(ValueError, match="outside release input"):
        build_bundle(root, readme)
    assert readme.read_bytes() == b"preserve this source"


def test_control_delivery_files_are_selected_without_building_archive():
    selected = {path.relative_to(ROOT).as_posix() for path in collect_files(ROOT)}
    required = {
        "dsnnml/service/cnn_control_lifecycle.py", "dsnnml/service/cnn_control_dispatch_gate.py",
        "dsnnml/service/cnn_control_retry_claim.py", "dsnnml/service/cnn_control_retry_admission.py",
        "tests/service/test_cnn_control_http_generations.py", "tests/service/test_cnn_control_queued_changes.py",
        "design/CNN受控训练与恢复接入指南.md", "design/prototype/cnn-control-recovery.html",
        "design/前端参数清单.json",
    }
    assert required <= selected


def test_release_carries_imported_cnn_stop_contract_and_acceptance(tmp_path):
    """External teams receive the implemented contract, examples and regressions."""
    path = tmp_path / "onnx-recovery-candidate.zip"
    build_bundle(ROOT, path)
    required = {
        "dsnnml/service/onnx_process_authority.py",
        "dsnnml/service/onnx_initialization_store.py",
        "dsnnml/service/onnx_import_api.py",
        "dsnnml/service/onnx_import_schemas.py",
        "dsnnml/service/onnx_import_preview.py",
        "dsnnml/service/onnx_initialization_preview.py",
        "dsnnml/service/cnn_onnx_initialization.py",
        "dsnnml/training/onnx_cnn_mapping.py",
        "dsnnml/training/onnx_cnn_equivalence.py",
        "dsnnml/training/onnx_training_probe.py",
        "dsnnml/training/onnx_initialization.py",
        "tests/service/test_onnx_normalized_api.py",
        "tests/service/test_onnx_flattened_api.py",
        "tests/service/test_onnx_flattened_execution.py",
        "tests/service/test_onnx_flattened_probe_preview.py",
        "design/api/openapi.json",
        "design/api/HTTP_API_REFERENCE.md",
        "dsnnml/service/job_manager.py",
        "dsnnml/service/node_worker.py",
        "dsnnml/service/retry_validation.py",
        "dsnnml/domain/recovery_capabilities.py",
        "tests/service/test_onnx_stopped_admission.py",
        "tests/service/test_onnx_service_exit.py",
        "tests/service/test_onnx_multigeneration.py",
        "tests/service/test_onnx_ancestor_recovery.py",
        "tests/service/test_onnx_cancellation.py",
        "tests/service/test_stage_manifest.py",
        "dsnnml/service/stage_manifest.py",
        "tests/service/test_onnx_import_hard_exit.py",
        "design/ONNX批准架构训练适配规划.md",
        "design/API接入总规范.md",
    }
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read("RELEASE-MANIFEST.json"))
        entries = {item["path"]: item for item in manifest["files"]}
        for name in required:
            assert name in entries, "missing approved import recovery delivery: " + name
            raw = archive.read(name)
            assert raw == (ROOT / name).read_bytes()
            assert entries[name]["sha256"] == "sha256:" + hashlib.sha256(raw).hexdigest()
        assert b"ONNX_RECOVERY_NOT_READY" in archive.read("design/ONNX批准架构训练适配规划.md")
        assert not any(name.startswith((".artifact-work/", "outputs/", ".git/")) for name in archive.namelist())


def test_release_includes_every_tracked_source_file():
    if not (ROOT / ".git").exists() or shutil.which("git") is None:
        pytest.skip("tracked-source coverage requires a Git checkout and Git executable")
    result = subprocess.run(
        ["git", "-c", "safe.directory=" + ROOT.as_posix(), "-C", str(ROOT),
         "ls-files", "-z"],
        capture_output=True, check=True, timeout=30,
    )
    # An approved working-tree deletion/rename is not an input to a new release.
    # Still require every tracked file that remains present, plus explicit inputs.
    tracked = {name for name in result.stdout.decode("utf-8").split("\0")
               if name and (ROOT / name).is_file()}
    selected = {path.relative_to(ROOT).as_posix() for path in collect_files(ROOT)}
    assert tracked, "Git checkout must have tracked sources"
    assert not tracked - selected, "tracked files omitted from release: " + repr(sorted(tracked - selected))


def test_release_contains_documented_install_inputs(tmp_path):
    archive_path = tmp_path / "install-inputs.zip"
    build_bundle(ROOT, archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        assert b"requirements-cuda-py38.txt" in archive.read("README.md")
        for name in (
            "requirements-cuda-py38.txt", ".gitattributes",
            "deployment/docker/requirements-service-py38.lock",
            "deployment/docker/requirements-grpc-py38.lock",
            "deployment/docker/requirements-fmu-py38.lock",
            "deployment/docker/requirements-optuna-py38.lock",
            "deployment/docker/verify-offline-wheelhouse.sh",
            "deployment/docker/Dockerfile.offline",
            "scripts/verify_wheelhouse_bootstrap.py",
            "contracts/python-wheelhouse-profiles-manifest.schema.json",
            "dsnnml/service/wheelhouse_profiles.py",
            "dsnnml/service/wheel_dependencies.py",
            "tests/service/test_wheelhouse_profiles.py",
            "tests/deployment/test_offline_profile_flow.py",
        ):
            assert name in archive.namelist(), "missing installation/source policy: " + name
            assert archive.read(name) == (ROOT / name).read_bytes()


def test_release_bundle_is_deterministic_and_excludes_local_state(tmp_path):
    first = tmp_path / "first.zip"
    second = tmp_path / "second.zip"

    first_result = build_bundle(ROOT, first)
    second_result = build_bundle(ROOT, second)

    assert first_result["sha256"] == second_result["sha256"]
    with zipfile.ZipFile(first) as archive:
        names = set(archive.namelist())
        manifest = json.loads(archive.read("RELEASE-MANIFEST.json"))
        for item in manifest["files"]:
            raw = archive.read(item["path"])
            assert len(raw) == item["size"]
            assert "sha256:" + hashlib.sha256(raw).hexdigest() == item["sha256"]
            assert raw == (ROOT / item["path"]).read_bytes()

    assert "README.md" in names
    for module in ("anomaly_preview_process", "anomaly_preview_receipt", "anomaly_preview_budget",
                   "anomaly_search_isolated_preview", "anomaly_restart_delivery"):
        assert f"dsnnml/service/{module}.py" in names
    for example in ("examples/cnn_temporal_preflight/graph_validation_request.json",
                    "examples/cnn_temporal_preflight/validation_request.json",
                    "examples/cnn_nd/conv1d/production_order.json", "examples/cnn_nd/conv3d/production_order.json"):
        assert example in names
    for document in ("CONTEXT.md", "CODEX_RECONCILIATION.md", "EXTERNAL_INTEGRATION_TASKS.md"):
        assert document in names
        assert any(item["path"] == document for item in manifest["files"])
    assert "scripts/probe_cnn_capacity_matrix.py" in names
    assert "scripts/verify_cnn_api_scheduling.py" in names
    assert "scripts/_windows_job_resources.py" in names
    assert "scripts/_linux_process_resources.py" in names
    assert "scripts/probe_gpu_memory.py" in names
    assert "scripts/_gpu_memory_session.py" in names
    assert "scripts/verify_cnn_capacity.py" in names
    assert "deployment/docker/compose.dsnnml.yaml" in names
    assert "sample_data/minimal_field_chain/production_order.local.json" in names
    assert "sample_data/minimal_field_surrogate/production_order.local.json" in names
    assert (
        "sample_data/minimal_reduction_rom/production_order.pod.local.json" in names
    )
    assert "RELEASE-MANIFEST.json" in names
    assert manifest["file_count"] == len(names) - 1
    assert not any(
        forbidden in name.split("/")
        for name in names
        for forbidden in (".git", ".venv", ".venv38", ".venv312", ".runtime312", "outputs", "__pycache__")
    )
