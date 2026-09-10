"""Run inside a disposable Linux container with pre-downloaded FMU wheels.

Installs only into an owned temporary directory, never the base image. Invoke
with Docker --network none and a read-only source/wheelhouse mount.
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--wheelhouse", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not sys.platform.startswith("linux") or sys.version_info[:2] != (3, 8):
        raise RuntimeError("This validation requires Linux Python 3.8")
    wheels = sorted(args.wheelhouse.glob("*.whl"))
    if not wheels:
        raise ValueError("FMU wheelhouse is empty")
    with tempfile.TemporaryDirectory(prefix="dsnnml-fmu-installed-") as temporary:
        installed = Path(temporary) / "site"
        env = dict(os.environ, PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK="1",
                   PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(installed))
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps", "--target", str(installed),
                        str(args.wheel), *map(str, wheels)], env=env, check=True)
        subprocess.run([sys.executable, "-m", "pip", "check"], env=env, check=True)
        subprocess.run([sys.executable, str(args.source / "scripts/verify_installed_evolution.py"),
                        "--installed", str(installed), "--wheel", str(args.wheel), "--source", str(args.source),
                        "--report", str(args.report), "--fmu"], cwd=temporary, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
