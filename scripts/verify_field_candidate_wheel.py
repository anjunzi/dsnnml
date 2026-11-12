"""Explicit minimal CPU acceptance against an isolated wheel installation.

Reuses the caller's existing test/runtime dependencies; does not install, probe
GPU, migrate data, deploy, or approve production. Run from any working directory.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from runpy import run_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "installed", "wheel", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--cpu-acceptance", action="store_true", help="Allow tiny synthetic CPU training/HTTP/retry tests")
    args = parser.parse_args()
    if not args.cpu_acceptance:
        parser.error("this acceptance runs CPU training; pass --cpu-acceptance explicitly")
    if args.report.exists():
        parser.error("report already exists; use a new evidence path")
    tools = run_path(str(Path(__file__).with_name("audit_execution_context.py")))
    audit = run_path(str(Path(__file__).with_name("audit_wheel_identity.py")))["audit"]
    source, installed = args.source.resolve(), args.installed.resolve()
    sys.path[:] = [str(installed)] + [p for p in sys.path if p and Path(p).resolve() != source]
    os.environ.update(PYTHONPATH=str(installed), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      PYTHONDONTWRITEBYTECODE="1")
    import dsnnml

    Path(dsnnml.__file__).resolve().relative_to(installed)
    report = {"status": "failed", "python": sys.version, "package": dsnnml.__file__,
              "wheel_sha256": hashlib.sha256(args.wheel.read_bytes()).hexdigest(),
              "production_approved": False, "dependencies": "reused_existing_environment"}
    try:
        identity = audit(source, args.wheel, installed)
        report["matched_package_files"] = identity["file_count"]
        report["package_manifest_sha256"] = identity["package_manifest_sha256"]
        # Tests/configs are source-owned; the already-imported algorithm package
        # and child worker PYTHONPATH remain the isolated installation.
        sys.path.append(str(source))
        before = tools["snapshot"](source)
        report["execution_context"] = before
        import pytest

        old_cwd = Path.cwd()
        with tempfile.TemporaryDirectory(prefix="dsnnml-field-wheel-") as temporary:
            os.chdir(temporary)
            try:
                report["pytest_exit_code"] = pytest.main(["-p", "no:cacheprovider", "--import-mode=importlib",
                    "--basetemp", str(Path(temporary) / "pytest"),
                    str(source / "tests/service/test_field_candidate_api.py"), "-q"])
            finally:
                os.chdir(old_cwd)
        for name, module in list(sys.modules.items()):
            if name == "dsnnml" or name.startswith("dsnnml."):
                filename = getattr(module, "__file__", None)
                if filename:
                    Path(filename).resolve().relative_to(installed)
        if report["pytest_exit_code"] != 0:
            raise RuntimeError("installed FieldSurrogate public acceptance failed")
        tools["require_unchanged"](before, tools["snapshot"](source))
        if audit(source, args.wheel, installed) != identity:
            raise ValueError("package identity changed during CPU acceptance")
        report["before_after_context_matched"] = True
        report["status"] = "passed"
    finally:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        tools["write_report"](args.report, report)
    print(json.dumps({key: value for key, value in report.items() if key != "execution_context"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
