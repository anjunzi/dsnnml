from __future__ import annotations

import subprocess
import sys
from pathlib import Path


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
