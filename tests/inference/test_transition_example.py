import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.run_transition_example import run


def test_public_transition_example_and_no_overwrite(tmp_path):
    root = run(tmp_path / "example")
    raw = (root / "verification.json").read_bytes()
    report = json.loads(raw)
    assert report["expected_outputs"] == [0., 5.5, 20., 30.]
    assert report["synthetic_models"] and not report["training_performed"]
    assert not report["lost_response_recovery_verified"]
    trace = report["grpc_trace"]
    assert report["latest_response_replay_verified"]
    assert len(trace) == 19
    assert sum(item["status"] == "FAILED_PRECONDITION" for item in trace) == 4
    assert trace[-1]["status"] == "NOT_FOUND"
    with pytest.raises(FileExistsError):
        run(root)
    assert (root / "verification.json").read_bytes() == raw


@pytest.mark.parametrize("fork_policy", [None, "0"])
def test_real_transition_cli_and_existing_directory_refusal(tmp_path, fork_policy):
    output = tmp_path / "transition-example"
    command = [sys.executable, "-B", "-X", "utf8", "-m", "scripts.run_transition_example",
               "--output-dir", str(output)]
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
    assert report["training_performed"] is report["production_deployment"] is False
    trace = report["grpc_trace"]
    steps = [item for item in trace if item["method"] == "StepTransition" and item["status"] == "OK"]
    assert [item["response"]["outputs"] for item in steps] == [
        [0.], [0.], [5.5], [5.5], [20.], [20.], [30.], [30.]]
    assert sum(item["status"] == "FAILED_PRECONDITION" for item in trace) == 4
    assert trace[-1]["status"] == "NOT_FOUND"
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    refused = subprocess.run(command, **kwargs)
    assert refused.returncode != 0
    assert {path.name: path.read_bytes() for path in output.iterdir()} == before
