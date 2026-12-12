"""Qualified graph output and publication-only recovery via ordinary HTTP tests.

Reuse actual one-epoch CPU model fixtures and existing production/retry APIs;
only the external S3 SDK is replaced by MemoryS3.
"""

from tests.service.derived_pod_output_acceptance import (
    test_v8_actual_derived_pod_publishes_original_bytes_and_recovers_without_training as test_v8_actual_derived_pod_publishes_original_bytes_and_recovers_without_training,
)
from tests.service.saved_gnn_output_acceptance import (
    test_v7_actual_saved_gnn_publishes_original_bytes_and_recovers_without_training as test_v7_actual_saved_gnn_publishes_original_bytes_and_recovers_without_training,
)


def test_service_help_names_independent_qualified_graph_scopes():
    import os
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-B", "-m", "scripts.serve", "--help"],
                            env={**os.environ, "PYTHONUTF8": "1"}, capture_output=True,
                            text=True, encoding="utf-8", timeout=15)
    assert result.returncode == 0, result.stderr
    for scope in ("graph_saved_gnn", "graph_derived_pod"):
        assert scope in result.stdout
    assert "默认关闭" in result.stdout and "不含微调、其它组合或GPU" in result.stdout
    assert "v8尚未开放" not in result.stdout
