"""Independent process policy; SDK imports must not configure their host."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux standalone process policy")
@pytest.mark.parametrize("value", ["1", "", "false"])
@pytest.mark.parametrize("entry", ["service", "acceptance", "switch", "transition"])
def test_standalone_entry_rejects_conflicting_policy_before_output(tmp_path, value, entry):
    output = tmp_path / "must-not-exist"
    arguments = (["-m", "scripts.serve_inference", "--registry-dir", str(output),
                  "--model", "missing=not-a-model.onnx"] if entry == "service" else
                 ["-m", {"acceptance": "scripts.run_grpc_acceptance",
                         "switch": "scripts.run_inference_switch_example",
                         "transition": "scripts.run_transition_example"}[entry],
                  "--output-dir", str(output)])
    result = subprocess.run([sys.executable, "-B", *arguments], cwd=str(ROOT),
                            env=dict(os.environ, GRPC_ENABLE_FORK_SUPPORT=value),
                            capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert result.returncode == 2
    assert "GRPC_ENABLE_FORK_SUPPORT" in result.stderr
    assert "fork" in result.stderr
    assert not output.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux standalone process policy")
@pytest.mark.parametrize("entry", ["service", "acceptance", "switch", "transition"])
def test_standalone_entry_rejects_already_imported_grpc(tmp_path, entry):
    output = tmp_path / "must-not-exist"
    module = {"service": "scripts.serve_inference", "acceptance": "scripts.run_grpc_acceptance",
              "switch": "scripts.run_inference_switch_example",
              "transition": "scripts.run_transition_example"}[entry]
    function = "entrypoint" if entry == "service" else "main"
    arguments = (["--registry-dir", str(output), "--model", "missing=not-a-model.onnx"]
                 if entry == "service" else ["--output-dir", str(output)])
    code = ("import grpc, sys; from " + module + " import " + function + "; "
            "sys.exit(" + function + "(" + repr(arguments) + "))")
    result = subprocess.run([sys.executable, "-B", "-c", code, str(output)], cwd=str(ROOT),
                            env=dict(os.environ, GRPC_ENABLE_FORK_SUPPORT="0"),
                            capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert result.returncode == 2
    assert "初始化" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("value", [None, "1"])
@pytest.mark.parametrize("module", ["dsnnml.inference.grpc_server",
                                   "scripts.run_inference_switch_example",
                                   "scripts.run_transition_example"])
def test_sdk_import_does_not_change_host_fork_policy(value, module):
    env = dict(os.environ)
    if value is None:
        env.pop("GRPC_ENABLE_FORK_SUPPORT", None)
    else:
        env["GRPC_ENABLE_FORK_SUPPORT"] = value
    code = ("import os,json; import " + module + "; "
            "print(json.dumps({'fork':os.environ.get('GRPC_ENABLE_FORK_SUPPORT')}))")
    result = subprocess.run([sys.executable, "-B", "-c", code], cwd=str(ROOT), env=env,
                            capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"fork": value}
