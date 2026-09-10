from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_packaged_dataset_catalog_matches_public_contract():
    import json
    from importlib import resources

    project_root = Path(__file__).resolve().parents[1]
    public = json.loads((project_root / "contracts/dataset-contracts.json").read_text("utf-8"))
    packaged = json.loads(resources.read_text("dsnnml.domain", "dataset-contracts.json", "utf-8"))
    assert packaged == public


def test_dataset_catalog_api_works_without_source_checkout(tmp_path):
    """An installed package must serve capabilities without repository files."""
    import shutil

    project_root = Path(__file__).resolve().parents[1]
    shutil.copytree(
        project_root / "dsnnml",
        tmp_path / "dsnnml",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from fastapi.testclient import TestClient; "
                "from dsnnml.service.app import create_app; "
                "app = create_app(jobs_dir='jobs'); "
                "client = TestClient(app); "
                "response = client.get('/capabilities/dataset-contracts'); "
                "assert response.status_code == 200; "
                "assert len(response.json()['contracts']) == 10; "
                "app.state.manager.shutdown(wait=True)"
            ),
        ],
        cwd=str(tmp_path),
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr


def test_standard_library_operational_clis_import_without_torch_site_packages():
    project_root = Path(__file__).resolve().parents[1]

    completed = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            (
                "import dsnnml.service.deployment_preflight_cli; "
                "import dsnnml.service.remote_evidence_record_cli; "
                "import dsnnml.service.remote_evidence_manifest_cli; "
                "import dsnnml.service.remote_production_gate_cli; "
                "import dsnnml.service.remote_production_review_cli"
            ),
        ],
        cwd=str(project_root),
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )

    assert completed.returncode == 0, completed.stderr


def test_service_public_exports_remain_available():
    from dsnnml.service import JobManager, JobStatus, create_app

    assert callable(create_app)
    assert JobManager.__name__ == "JobManager"
    assert JobStatus.__name__ == "JobStatus"
