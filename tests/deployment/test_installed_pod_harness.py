"""Guard installed-only verification reporting without duplicating CPU work."""

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.verify_installed_pod import (
    EXPECTED_TESTS,
    SUITES,
    TEST_FILES,
    check_imports,
    junit_counts,
)


@pytest.mark.parametrize("relative_paths", [False, True])
@pytest.mark.parametrize("suite", ["readiness", "lifecycle"])
def test_cli_isolates_standalone_children_and_rejects_incomplete_test_selection(tmp_path, relative_paths, suite):
    from tests.deployment.test_installed_pod_fixtures import _source

    source = _source(tmp_path / "source")
    (source / "scripts").mkdir()
    for name in ("projection", "identification"):
        example = source / ("examples/pod_" + name + "_preflight")
        example.mkdir()
        (example / "prepare_request.py").write_text("", encoding="utf-8")
    (source / "dsnnml/service").mkdir()
    (source / "dsnnml/service/__init__.py").write_text("", encoding="utf-8")
    (source / "dsnnml/service/production_pod_qualification.py").write_text("", encoding="utf-8")
    installed, wheel = tmp_path / "installed", tmp_path / "fixture.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for path in (source / "dsnnml").rglob("*.py"):
            relative = path.relative_to(source)
            target = installed / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
            archive.write(path, relative.as_posix())
    service = source / "tests/service"
    service.mkdir()
    (source / "tests/__init__.py").write_text("", encoding="utf-8")
    (service / "__init__.py").write_text("", encoding="utf-8")
    ordinary = 'def test_fixture():\n    assert True\n'
    child = '''import multiprocessing, os, subprocess, sys
from pathlib import Path
def spawned(queue):
    import dsnnml
    queue.put(dsnnml.__file__)
def test_standalone_child():
    result = subprocess.run([sys.executable, "-B", "-c", "import dsnnml; print(dsnnml.__file__)"],
        cwd=str(Path(__file__).resolve().parents[2]), capture_output=True, text=True, check=True)
    assert Path(result.stdout.strip()).resolve().parent.parent == Path(os.environ["EXPECTED_INSTALL"]).resolve()
    context = multiprocessing.get_context("spawn")
    queue = context.Queue()
    process = context.Process(target=spawned, args=(queue,))
    process.start()
    try:
        observed = queue.get(timeout=15)
        process.join(15)
        assert process.exitcode == 0
        assert Path(observed).resolve().parent.parent == Path(os.environ["EXPECTED_INSTALL"]).resolve()
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
        queue.close()
'''
    selected_files, expected_count = SUITES[suite]
    for index, name in enumerate(selected_files):
        filename, _, classname = name.partition("::")
        code = child if index == 0 else ordinary
        if classname:
            code = "class " + classname + ":\n    def test_fixture(self):\n        assert True\n"
        (service / filename).write_text(code, encoding="utf-8")
    report, work = tmp_path / "report.json", tmp_path / "work"
    tool = Path(__file__).resolve().parents[2] / "scripts/verify_installed_pod.py"
    invocation_root = tool.parents[1]
    def argument(path):
        return os.path.relpath(path, invocation_root) if relative_paths else str(path)

    result = subprocess.run([sys.executable, "-I", "-B", argument(tool), "--installed", argument(installed),
        "--source", argument(source), "--wheel", argument(wheel), "--work", argument(work), "--report", argument(report),
        "--suite", suite],
        cwd=str(invocation_root),
        env=dict(os.environ, EXPECTED_INSTALL=str(installed), PYTHONDONTWRITEBYTECODE="1"),
        capture_output=True, text=True, timeout=45,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    assert result.returncode == 1, result.stdout + result.stderr
    assert report.exists(), result.stdout + result.stderr
    value = json.loads(report.read_text(encoding="utf-8"))
    assert value["counts"] == dict(tests=len(selected_files), failures=0, errors=0, skipped=0), result.stdout
    assert value["status"] == "failed", "partial fixture selection must never certify the complete suite"
    assert value["expected_counts"]["tests"] == expected_count
    assert value["suite"] == suite
    assert value["fixture_identity_verified"] is True
    assert value["minimal_cpu_orders_executed"] is False
    assert value["original_identification_fitting_executed"] is False
    assert Path(value["context_before"]) == work / "before.json"
    assert Path(value["context_after"]) == work / "after.json"
    assert value["before_after_context_matched"] is True


def test_selection_covers_new_preflight_and_original_execution():
    assert len(TEST_FILES) == len(set(TEST_FILES)) == 8
    assert EXPECTED_TESTS == 152
    assert {"test_production_pod_qualification.py", "test_pod_dataset_validation_api.py",
            "test_pod_projection_order.py", "test_pod_identification_order.py"} <= set(TEST_FILES)


def test_import_guard_rejects_source_module(tmp_path, monkeypatch):
    import dsnnml

    installed = Path(dsnnml.__file__).resolve().parent.parent
    assert check_imports(installed) >= 1
    monkeypatch.setitem(sys.modules, "dsnnml.foreign_verification_fixture",
                        SimpleNamespace(__file__=str(tmp_path / "source/module.py")))
    with pytest.raises(ValueError):
        check_imports(installed)


@pytest.mark.parametrize("bad", [False, True])
def test_report_counts_require_actual_testcases(tmp_path, bad):
    path = tmp_path / "report.xml"
    case = "" if bad else '<testcase name="example" />'
    path.write_text('<testsuites><testsuite tests="1" failures="0" errors="0" skipped="0">'
                    + case + '</testsuite></testsuites>', encoding="utf-8")
    if bad:
        with pytest.raises(ValueError, match="count mismatch"):
            junit_counts(path)
    else:
        assert junit_counts(path) == dict(tests=1, failures=0, errors=0, skipped=0)


@pytest.mark.parametrize("platform", ["win32", "linux"])
@pytest.mark.parametrize("alteration", ["none", "missing", "wrong_reason", "wrong_case", "duplicate"])
def test_lifecycle_acceptance_requires_exact_platform_skip_evidence(tmp_path, platform, alteration):
    from scripts.verify_installed_pod import assess_suite

    cases = []
    for component in ("projection", "identification"):
        for mode in ("thread", "process"):
            name = "test_failed_windows_containment_never_enters_pod_algorithm[" + component + "-" + mode + "]"
            cases.append('<testcase classname="tests.service.test_pod_service_exit_lifecycle" name="' + name + '">'
                         + ('<skipped message="Windows Job assignment failure" />' if platform == "linux" else '')
                         + '</testcase>')
    cases.extend(f'<testcase classname="fixture" name="case{index}" />' for index in range(246))
    if alteration == "missing":
        cases.pop()
    elif alteration == "wrong_reason":
        cases[0] = cases[0].replace('Windows Job assignment failure', 'unexpected skip') if platform == "linux" else cases[0].replace('</testcase>', '<skipped message="unexpected skip" /></testcase>')
    elif alteration == "wrong_case":
        cases[0] = cases[0].replace('projection-thread', 'foreign-case') if platform == "linux" else cases[0].replace('</testcase>', '<failure /></testcase>')
    elif alteration == "duplicate":
        cases[1] = cases[0]
    skipped = sum('<skipped' in case for case in cases)
    failures = sum('<failure' in case for case in cases)
    path = tmp_path / "report.xml"
    path.write_text(f'<testsuites><testsuite tests="{len(cases)}" failures="{failures}" errors="0" skipped="{skipped}">'
                    + ''.join(cases) + '</testsuite></testsuites>', encoding="utf-8")
    assessment = assess_suite(path, "lifecycle", platform)
    assert assessment["selection_verified"] is (alteration == "none")


