import json
import zipfile
from pathlib import Path

from scripts.build_release_bundle import build_bundle

ROOT = Path(__file__).resolve().parents[2]


def test_release_bundle_is_deterministic_and_excludes_local_state(tmp_path):
    first = tmp_path / "first.zip"
    second = tmp_path / "second.zip"

    first_result = build_bundle(ROOT, first)
    second_result = build_bundle(ROOT, second)

    assert first_result["sha256"] == second_result["sha256"]
    with zipfile.ZipFile(first) as archive:
        names = set(archive.namelist())
        manifest = json.loads(archive.read("RELEASE-MANIFEST.json"))

    assert "README.md" in names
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
        for forbidden in (".git", ".venv", ".venv38", "outputs", "__pycache__")
    )
