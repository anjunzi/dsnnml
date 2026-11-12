"""Run minimal authorized CPU derived algorithm acceptance against an isolated wheel install.

Test harness comes from source; algorithm imports and subprocesses use installed.
Uses existing environment dependencies, not a clean dependency bootstrap.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installed", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    installed, source = args.installed.resolve(), args.source.resolve()
    if installed == source or not (installed / "dsnnml/__init__.py").is_file():
        raise ValueError("requires a separate installed package directory")
    os.environ["PYTHONPATH"] = str(installed)
    sys.path.insert(0, str(installed))
    import dsnnml

    assert Path(dsnnml.__file__).resolve().parent == installed / "dsnnml"
    with_path = subprocess.run([sys.executable, "-c", "import dsnnml; print(dsnnml.__file__)"],
        cwd=str(installed.parent), capture_output=True, text=True, timeout=30, check=True)
    assert Path(with_path.stdout.strip()).resolve() == installed / "dsnnml/__init__.py"
    # Only the tests/ package needs source access; dsnnml.__path__ remains installed.
    sys.path.append(str(source))
    import pytest

    return pytest.main([str(source / "tests/service/test_algorithm_designed_chain.py"),
                        "--import-mode=importlib", "-q", "--disable-warnings"])


if __name__ == "__main__":
    raise SystemExit(main())
