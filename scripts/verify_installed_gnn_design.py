"""Run minimal authorized CPU GNN or fixed composition acceptance from a wheel.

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
    parser.add_argument("--derived-field", action="store_true", help="Validate derived POD/custom GNN composition")
    parser.add_argument("--derived-temporal", action="store_true", help="Validate derived same-grid POD/LSTM composition")
    parser.add_argument("--joint-temporal", action="store_true", help="Validate joint temporal CPU training and fresh")
    parser.add_argument("--joint-candidate-kernel", action="store_true",
                        help="Run authorized minimal Joint candidate CPU kernel, artifact and inline Run tests")
    parser.add_argument("--joint-candidate-worker", action="store_true",
                        help="Run authorized minimal Joint candidate production node spawn and recovery tests")
    parser.add_argument("--joint-candidate-preview", action="store_true",
                        help="Validate read-only Joint preview with authorized tiny CPU parent fixtures and HTTP")
    parser.add_argument("--joint-candidate-runtime", action="store_true",
                        help="Run authorized minimal CPU internal order binding, epoch retry and spawn tests")
    parser.add_argument("--joint-candidate-admission", action="store_true",
                        help="Validate file-only Joint authority guards and the closed public retry gate")
    parser.add_argument("--guarded-reservation", action="store_true",
                        help="Validate SQLite authority-bound reservation and retry; no training or dispatch")
    parser.add_argument("--joint-candidate-lifecycle", action="store_true",
                        help="Run authorized minimal CPU internal JobManager admission, spawn, recovery and fault tests")
    parser.add_argument("--joint-candidate-assessment", action="store_true",
                        help="Run authorized minimal CPU Joint paired ONNX assessment, preview and recovery tests")
    parser.add_argument("--joint-candidate-api", action="store_true",
                        help="Run authorized minimal Joint CPU HTTP admission, assessment, retry and gate tests")
    parser.add_argument("--joint-candidate-generations", action="store_true",
                        help="Run authorized tiny CPU Joint generations, direct retry and lineage rejection tests")
    parser.add_argument("--joint-candidate-restart", action="store_true",
                        help="Run authorized tiny CPU explicit no-progress Joint restart and retry tests")
    parser.add_argument("--joint-candidate-process", action="store_true",
                        help="Run tiny CPU Joint whole-Run spawn, retry, restart and owned-process cancellation tests")
    parser.add_argument("--sac-designed", action="store_true",
                        help="Run minimal CPU SAC design, training, ONNX and HTTP acceptance")
    parser.add_argument("--sac-resume", action="store_true",
                        help="Run minimal CPU SAC complete-episode state and HTTP retry acceptance")
    args = parser.parse_args()
    if sum((args.derived_field, args.derived_temporal, args.joint_temporal,
            args.joint_candidate_kernel, args.joint_candidate_worker, args.joint_candidate_preview,
            args.joint_candidate_runtime, args.joint_candidate_admission, args.guarded_reservation,
            args.joint_candidate_lifecycle, args.joint_candidate_assessment, args.joint_candidate_api,
            args.joint_candidate_generations, args.joint_candidate_restart, args.joint_candidate_process,
            args.sac_designed, args.sac_resume)) > 1:
        parser.error("select only one composition suite")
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

    suite = "test_derived_field_cpu_chain.py" if args.derived_field else "test_gnn_designed_chain.py"
    if args.derived_temporal:
        if args.derived_field:
            raise ValueError("select only one derived composition suite")
        suite = "test_derived_temporal_cpu_chain.py"
    suites = [str(source / "tests/service" / suite)]
    if args.derived_temporal:
        suites.append(str(source / "tests/service/test_temporal_ordinary_resume_api.py"))
        suites.append(str(source / "tests/service/test_temporal_retraining.py"))
    if args.joint_temporal:
        suites = [str(source / "tests/service" / name) for name in (
            "test_joint_temporal.py", "test_joint_retraining.py", "test_joint_training_contract.py",
            "test_joint_resume_api.py", "test_joint_snapshot.py", "test_joint_parent.py")]
    if args.joint_candidate_kernel:
        suites = [str(source / "tests/training" / name) for name in (
            "test_joint_candidate.py", "test_joint_candidate_artifact.py")]
        suites.append(str(source / "tests/service/test_joint_candidate_execution.py"))
    if args.joint_candidate_worker:
        suites = [str(source / "tests/service/test_joint_candidate_worker.py")]
    if args.joint_candidate_preview:
        suites = [str(source / "tests/service/test_joint_candidate_validation.py")]
    if args.joint_candidate_runtime:
        suites = [str(source / "tests/service/test_joint_candidate_runtime.py")]
    if args.joint_candidate_admission:
        suites = [str(source / "tests/service/test_joint_candidate_admission.py")]
    if args.guarded_reservation:
        suites = [str(source / "tests/service/test_guarded_reservation.py")]
    if args.joint_candidate_lifecycle:
        suites = [str(source / "tests/service/test_joint_candidate_lifecycle.py")]
    if args.joint_candidate_assessment:
        suites = [str(source / "tests/service/test_joint_candidate_assessment.py")]
    if args.joint_candidate_api:
        suites = [str(source / "tests/service/test_joint_candidate_api.py")]
    if args.joint_candidate_generations:
        suites = [str(source / "tests/service/test_joint_candidate_generations.py")]
    if args.joint_candidate_restart:
        suites = [str(source / "tests/service/test_joint_candidate_restart.py")]
    if args.joint_candidate_process:
        suites = [str(source / "tests/service/test_joint_candidate_process.py")]
    if args.sac_designed:
        suites = [str(source / "tests/service" / name) for name in (
            "test_sac_designed_training.py", "test_sac_design_api.py", "test_sac_simulation.py")]
    if args.sac_resume:
        suites = [str(source / "tests/training/test_sac_resume.py"),
                  str(source / "tests/service/test_sac_resume_api.py")]
    return pytest.main(suites + ["--import-mode=importlib", "-q", "--disable-warnings"])


if __name__ == "__main__":
    raise SystemExit(main())
