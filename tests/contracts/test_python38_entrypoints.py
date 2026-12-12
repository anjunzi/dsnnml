"""Current operator examples must use the accepted controlled runtime entrypoints."""

import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_sample_commands_do_not_use_retired_python_environments():
    stale = []
    for path in sorted((ROOT / "sample_data").rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        for block in re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.DOTALL):
            for environment in re.findall(r"\.(?:venv|runtime)\d+", block):
                if environment not in {".venv38", ".runtime38"}:
                    stale.append((path.relative_to(ROOT).as_posix(), environment))
    assert not stale, f"Current sample commands reference retired environments: {stale!r}"


def test_windows_compose_and_launcher_default_to_the_same_python38_image():
    expected = "dsnnml/service:py38-cpu-windows-test"
    compose = yaml.safe_load((ROOT / "deployment/windows/compose.windows-test.yaml").read_text("utf-8"))
    for service in ("jobs-init", "api"):
        assert compose["services"][service]["image"] == "${DSNNML_IMAGE:-" + expected + "}"
    launcher = (ROOT / "deployment/windows/Deploy-Windows10.ps1").read_text("utf-8")
    default = re.search(r'\[string\]\$Image\s*=\s*"([^"]+)"', launcher)
    assert default is not None and default.group(1) == expected


def test_linter_preserves_runtime_evaluated_python38_annotations():
    source = ("from __future__ import annotations\n"
              "from typing import Dict, Union\n"
              "value: Dict[str, Union[str, int]] = {}\n")
    result = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--select", "UP006,UP007",
         "--stdin-filename", "dsnnml/service/runtime_annotations.py", "-"],
        input=source, text=True, capture_output=True, cwd=str(ROOT), timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
