"""Check native import order in fresh processes; never repair or train.

Run with the target interpreter: python -m scripts.verify_native_imports
Exit 1 means this environment failed the import gate, not a test runner error.
Passing imports alone does not certify training, export, or deployment.
"""

import argparse
import json
import subprocess
import sys

ORDERS = (
    ("onnx",),
    ("numpy", "onnx"),
    ("pandas", "onnx"),
    ("pyarrow", "onnx"),
    ("onnx", "pandas", "pyarrow"),
)
MARKER = "DSNNML_NATIVE_IMPORT_RESULT="
CHILD = r'''
import importlib, json, sys
completed = []
for name in sys.argv[1:]:
    try:
        importlib.import_module(name)
    except Exception as error:
        print("DSNNML_NATIVE_IMPORT_RESULT=" + json.dumps({
            "completed": completed, "failed_module": name,
            "error_type": type(error).__name__}, sort_keys=True), flush=True)
        raise SystemExit(1)
    completed.append(name)
print("DSNNML_NATIVE_IMPORT_RESULT=" + json.dumps({"completed": completed}, sort_keys=True), flush=True)
'''


def verify(timeout_seconds=20):
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 60:
        raise ValueError("timeout must be an integer between 1 and 60 seconds")
    results = []
    for order in ORDERS:
        row = {"order": list(order), "status": "failed"}
        try:
            process = subprocess.run(
                [sys.executable, "-I", "-B", "-c", CHILD, *order],
                stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            row["reason"] = "timeout"
        except OSError:
            row["reason"] = "process_start_failed"
        else:
            row["returncode"] = process.returncode
            lines = process.stdout.decode("utf-8", errors="replace").splitlines()
            reports = [line[len(MARKER):] for line in lines if line.startswith(MARKER)]
            try:
                report = json.loads(reports[0]) if len(reports) == 1 else None
            except (ValueError, RecursionError):
                report = None
            if process.returncode == 0 and report == {"completed": list(order)}:
                row["status"] = "passed"
            else:
                row["reason"] = "import_or_process_failed"
                # Never publish dependency stderr, environment variables or paths.
                if isinstance(report, dict):
                    failed = report.get("failed_module")
                    error = report.get("error_type")
                    if (isinstance(failed, str) and failed in order
                            and isinstance(error, str)
                            and error in {"ImportError", "ModuleNotFoundError", "OSError"}):
                        row.update(failed_module=failed, error_type=error)
        results.append(row)
    return {"schema_version": "1.0", "python_version": list(sys.version_info[:3]),
            "scope": "fresh isolated-process imports only", "environment_modified": False,
            "training_performed": False, "deployment_verified": False,
            "passed": all(row["status"] == "passed" for row in results), "results": results}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout-seconds", type=int, default=20)
    args = parser.parse_args(argv)
    if not 1 <= args.timeout_seconds <= 60:
        parser.error("timeout must be between 1 and 60 seconds")
    report = verify(args.timeout_seconds)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
