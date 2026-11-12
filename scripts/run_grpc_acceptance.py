"""Fixed tiny CPU gRPC acceptance; no training, install, deployment or arbitrary selectors.

python -m scripts.run_grpc_acceptance --output-dir NEW_DIRECTORY
Runs eight checks: listener/model registry, uncommitted/committed process exit,
persistent transition CLI and save-error fencing (the latter uses test doubles).
Linux policy is configured before pytest can import gRPC; SDK imports never do so.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, help="全新验收输出目录；拒绝覆盖")
    args = parser.parse_args(argv)
    from scripts.grpc_process_policy import configure_standalone_linux_grpc

    try:
        configure_standalone_linux_grpc()
        output = Path(args.output_dir).resolve()
        output.mkdir(parents=True, exist_ok=False)
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    import pytest

    root = Path(__file__).resolve().parents[1]
    selections = [
        "tests/inference/test_registry_grpc_restart.py",
        "tests/inference/test_transition_uncommitted_crash.py",
        "tests/inference/test_transition_commit_crash.py",
        "tests/inference/test_persistent_transition_grpc.py",
        "tests/inference/test_persistent_transition.py::test_store_failure_fences_local_state_and_restores_committed_prefix",
    ]
    return int(pytest.main([
        *(str(root / selection) for selection in selections),
        "-q", "-p", "no:cacheprovider", "--tb=short",
        "--basetemp=" + str(output / "work"),
        "--junitxml=" + str(output / "junit.xml"),
    ]))


if __name__ == "__main__":
    raise SystemExit(main())
