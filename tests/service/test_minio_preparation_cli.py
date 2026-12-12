"""Explicit acceptance command must never imply permission to train."""

import subprocess
import sys


def test_preparation_acceptance_requires_explicit_minimal_cpu_flag(tmp_path):
    output = tmp_path / "must-not-exist"
    result = subprocess.run([sys.executable, "-B", "-m", "scripts.verify_minio_publication",
        "--config", str(tmp_path / "absent-config"), "--output", str(output),
        "--prefix", "acceptance/output-never-used/", "--expected-image", "not-an-image",
        "--preparation-failure"], capture_output=True, text=True, timeout=20)
    assert result.returncode == 2
    assert "--preparation-failure requires --run-minimal-cpu" in result.stderr
    assert not output.exists()
