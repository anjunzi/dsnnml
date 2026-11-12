"""Run the documented command with a bounded subprocess, no training."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("fork_policy", [None, "0"])
def test_real_cli_and_existing_directory_refusal(tmp_path, fork_policy):
    output = tmp_path / "switch-example"
    command = [sys.executable, "-X", "utf8", "-m", "scripts.run_inference_switch_example", "--output-dir", str(output)]
    env = dict(os.environ)
    if fork_policy is None:
        env.pop("GRPC_ENABLE_FORK_SUPPORT", None)
    else:
        env["GRPC_ENABLE_FORK_SUPPORT"] = fork_policy
    kwargs = dict(cwd=str(Path(__file__).parents[2]), env=env, capture_output=True, text=True,
                  encoding="utf-8", timeout=45)
    result = subprocess.run(command, **kwargs)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((output / "verification.json").read_text(encoding="utf-8"))
    assert report["expected_outputs"] == [0, 1, 0, 10, 2]
    assert report["training_performed"] is report["production_deployment"] is False
    assert report["external_time_rollback_verified"] is report["exactly_once_verified"] is False
    for name, digest in report["model_sha256"].items():
        assert hashlib.sha256((output / (name + ".onnx")).read_bytes()).hexdigest() == digest
    trace = report["grpc_trace"]
    assert [(item["method"], item["status"]) for item in trace if item["status"] != "OK"] == [
        ("Step", "FAILED_PRECONDITION"), ("GetSession", "NOT_FOUND")]
    steps = [item for item in trace if item["method"] == "Step" and item["status"] == "OK"]
    assert [item["response"]["outputs"] for item in steps] == [[0.], [1.], [0.], [10.], [2.]]
    assert [item["response"]["binding_revision"] for item in steps] == ["1", "1", "2", "2", "3"]
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    refused = subprocess.run(command, **kwargs)
    assert refused.returncode != 0
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before
