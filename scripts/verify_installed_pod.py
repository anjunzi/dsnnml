"""Run minimal authorized POD CPU/HTTP tests against an isolated wheel install.

Run with Python -I. Test fixtures come from --source; all dsnnml imports and
owned child processes must use --installed. Existing dependencies are reused;
this is not dependency bootstrap, production approval or GPU acceptance.
"""

import argparse
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from runpy import run_path

TEST_FILES = (
    "test_production_pod_qualification.py",
    "test_production_pod_numerics.py",
    "test_production_pod_projection_numerics.py",
    "test_pod_dataset_validation_api.py",
    "test_pod_identification_preflight_api.py",
    "test_pod_projection_preflight_api.py",
    "test_pod_identification_order.py",
    "test_pod_projection_order.py",
)
EXPECTED_TESTS = 152
LIFECYCLE_FILES = (
    "test_pod_process_identity.py", "test_pod_process_ownership.py",
    "test_pod_launch_authority.py", "test_pod_launch_lifecycle.py",
    "test_pod_service_exit_lifecycle.py", "test_pod_hard_exit_lifecycle.py",
    "test_pod_projection_order.py", "test_pod_identification_order.py",
    "test_pod_identification_lifecycle.py", "test_node_worker.py",
    "test_service.py::TestIsolatedRunner", "test_order_repository.py",
    "test_pod_retry_admission.py", "test_recovery_capabilities.py",
    "test_pod_dispatch_authority.py", "test_pod_dispatch_lifecycle.py",
    "test_pod_active_cancellation.py", "test_pod_repeated_hard_exit.py",
)
SUITES = {"readiness": (TEST_FILES, EXPECTED_TESTS), "lifecycle": (LIFECYCLE_FILES, 250)}


def check_imports(installed):
    checked = 0
    for name, module in list(sys.modules.items()):
        if name == "dsnnml" or name.startswith("dsnnml."):
            filename = getattr(module, "__file__", None)
            if filename:
                Path(filename).resolve().relative_to(installed / "dsnnml")
                checked += 1
    if not checked:
        raise ValueError("no installed algorithm modules were loaded")
    return checked


def junit_counts(path):
    suites = list(ET.parse(path).getroot().iter("testsuite"))
    if not suites:
        raise ValueError("empty test report")
    result = {key: sum(int(s.attrib[key]) for s in suites)
              for key in ("tests", "failures", "errors", "skipped")}
    if sum(len(s.findall("testcase")) for s in suites) != result["tests"]:
        raise ValueError("test report count mismatch")
    return result


def assess_suite(path, suite, platform):
    """Require full counts, unique case identities and exact platform skips."""
    counts = junit_counts(path)
    cases = list(ET.parse(path).getroot().iter("testcase"))
    identities = [(case.get("classname"), case.get("name")) for case in cases]
    skipped = [(case.get("classname"), case.get("name"), node.get("message"))
               for case in cases for node in case.findall("skipped")]
    allowed = []
    if suite == "lifecycle" and platform == "linux":
        allowed = [("tests.service.test_pod_service_exit_lifecycle",
                    "test_failed_windows_containment_never_enters_pod_algorithm[" + component + "-" + mode + "]",
                    "Windows Job assignment failure")
                   for component in ("projection", "identification") for mode in ("thread", "process")]
    expected = dict(tests=SUITES[suite][1], failures=0, errors=0, skipped=len(allowed))
    verified = (platform in {"win32", "linux"} and counts == expected
                and len(set(identities)) == len(identities)
                and set(skipped) == set(allowed) and len(skipped) == len(allowed)
                and all(not case.findall("failure") and not case.findall("error") for case in cases))
    return dict(selection_verified=verified, counts=counts, expected_counts=expected,
                skipped_cases=[dict(classname=c, name=n, reason=r) for c, n, r in skipped])


def main():
    if not __debug__ or not sys.flags.isolated:
        raise ValueError("run without -O and with -I isolation")
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("installed", "source", "wheel", "work", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--suite", choices=sorted(SUITES), default="readiness")
    args = parser.parse_args()
    selected_files, _ = SUITES[args.suite]
    # Python 3.8 can retain a relative __main__.__file__. multiprocessing spawn
    # later resolves it after chdir; pin our actual entrypoint before moving.
    entrypoint = sys.modules["__main__"]
    if getattr(entrypoint, "__file__", None):
        entrypoint.__file__ = str(Path(entrypoint.__file__).absolute().resolve())
    verifier = Path(__file__).absolute().resolve()
    installed, source, wheel, work, output = (
        getattr(args, key).absolute().resolve() for key in ("installed", "source", "wheel", "work", "report"))
    if work.exists() or output.exists():
        raise ValueError("fresh work and report paths required; preserve previous evidence")
    audit = run_path(str(Path(__file__).with_name("audit_wheel_identity.py")))["audit"]
    context = run_path(str(Path(__file__).with_name("audit_execution_context.py")))
    fixtures = run_path(str(Path(__file__).with_name("installed_pod_fixtures.py")))
    identity = audit(source, wheel, installed)
    sys.path[:] = [value for value in sys.path if Path(value).resolve() != source]
    sys.path.insert(0, str(installed))
    os.environ.update(PYTHONPATH=str(installed), PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    work.mkdir(parents=True, exist_ok=False)
    fixture_root = work / "fixtures"
    fixture_manifest = fixtures["stage_fixtures"](source, fixture_root)
    fixture_report = work / "fixtures.json"
    context["write_report"](fixture_report, fixture_manifest)
    # -c children put cwd before PYTHONPATH; never run them in source checkout.
    os.chdir(str(fixture_root))
    import dsnnml

    if Path(dsnnml.__file__).resolve().parent != installed / "dsnnml":
        raise ValueError("parent imported source instead of installation")
    # Fixtures are importable for spawn, but contain no algorithm source. Put
    # them ahead of unrelated site-packages named tests, never ahead of installed.
    sys.path.insert(1, str(fixture_root))
    evidence = [verifier, verifier.with_name("audit_execution_context.py"),
                verifier.with_name("audit_wheel_identity.py"),
                verifier.with_name("installed_pod_fixtures.py"), fixture_report]
    evidence.extend(source / ("examples/pod_" + name + "_preflight/prepare_request.py")
                    for name in ("projection", "identification"))
    before = context["snapshot"](source, evidence=evidence)
    context["write_report"](work / "before.json", before)
    probe = subprocess.run([sys.executable, "-B", "-c",
        "import json,dsnnml; import dsnnml.service.production_pod_qualification as p; "
        "import tests.service.test_pod_projection_order as f; "
        "print(json.dumps([dsnnml.__file__,p.__file__,f.__file__]))"], cwd=str(fixture_root),
        check=True, capture_output=True, text=True, timeout=30,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    child_paths = json.loads(probe.stdout)
    if len(child_paths) != 3:
        raise ValueError("unexpected child import report")
    for filename in child_paths[:2]:
        Path(filename).resolve().relative_to(installed / "dsnnml")
    Path(child_paths[2]).resolve().relative_to(fixture_root / "tests")
    import pytest

    xml = work / "tests.xml"
    exit_code = int(pytest.main([str(fixture_root / "tests/service" / name) for name in selected_files] + [
        "-c", str(fixture_root / "pyproject.toml"), "--rootdir=" + str(fixture_root),
        "--confcutdir=" + str(fixture_root),
        "--import-mode=importlib", "-q", "--tb=short", "--basetemp=" + str(work / "tmp"),
        "--junitxml=" + str(xml)]))
    loaded = check_imports(installed)
    after = context["snapshot"](source, evidence=[xml] + evidence)
    context["write_report"](work / "after.json", after)
    context["require_unchanged"](before, after)
    fixtures["verify_fixtures"](source, fixture_root, fixture_manifest)
    if audit(source, wheel, installed) != identity:
        raise ValueError("source/wheel/installation changed during acceptance")
    assessment = assess_suite(xml, args.suite, sys.platform)
    passed = exit_code == 0 and assessment["selection_verified"]
    report = dict(status="passed" if passed else "failed", python=sys.version.split()[0],
        package_path=dsnnml.__file__, child_import_paths=child_paths, loaded_algorithm_modules=loaded,
        members_verified=identity["file_count"], wheel_sha256=identity["wheel_sha256"],
        package_manifest_sha256=identity["package_manifest_sha256"],
        test_exit_code=exit_code, suite=args.suite, **assessment,
        selected_files=list(selected_files), junit=str(xml),
        context_sha256=before["context_sha256"], before_after_context_matched=True,
        context_before=str(work / "before.json"), context_after=str(work / "after.json"),
        fixture_identity_verified=True, fixture_manifest=str(fixture_report),
        fixture_manifest_sha256=fixture_manifest["sha256"], fixture_root=str(fixture_root),
        minimal_cpu_orders_executed=passed, preflight_fitting_performed=False,
        original_identification_fitting_executed=passed, production_approved=False,
        limitations=["Existing dependencies, not clean offline bootstrap or approved dependency bytes.",
                     "Execution claims require the complete passing selection; false means not certified, not necessarily unexecuted.",
                     "Copied fixtures include examples/sample_data and exclude algorithm source; imports are checked separately.",
                     "Before/after snapshots cannot exclude transient concurrent changes.",
                     "No GPU, stress, production deployment or full-project release qualification."])
    context["write_report"](output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
