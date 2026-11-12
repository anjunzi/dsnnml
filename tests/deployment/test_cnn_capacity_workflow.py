import copy
import json
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import _gpu_memory_session as session
from scripts import verify_cnn_capacity as workflow
from scripts.generate_minimal_cnn_dataset import generate


def observation(uuid="GPU-test", value=10):
    return {"status": "complete", "devices": [{"uuid": uuid, "max_observed_used_mib": value}],
            "observations": []}


def test_gpu_context_samples_before_after_and_preserves_training_failure(monkeypatch):
    results = iter([observation(value=10), observation(value=20)])
    monkeypatch.setattr(session, "probe", lambda **kw: next(results))
    monitor = session.GPUMemorySession()
    with pytest.raises(RuntimeError, match="training failed"):
        with monitor:
            raise RuntimeError("training failed")
    report = monitor.report()
    assert report["status"] == "complete"
    assert [item["phase"] for item in report["observations"]] == ["before_service", "after_service"]
    assert report["max_observed_used_mib_by_uuid"] == {"GPU-test": 20}
    assert not monitor._thread.is_alive()
    with pytest.raises(RuntimeError, match="reused"):
        with monitor:
            pass


@pytest.mark.parametrize("result", [{"status": "partial", "devices": []},
    {"status": "failed", "devices": []}])
def test_gpu_preflight_blocks_service_when_query_missing(monkeypatch, result):
    monkeypatch.setattr(session, "probe", lambda **kw: result)
    monitor = session.GPUMemorySession()
    with pytest.raises(RuntimeError):
        with monitor:
            pytest.fail("must not launch service")
    assert monitor.report()["status"] == "failed"


def test_gpu_device_change_fails(monkeypatch):
    results = iter([observation(), observation("GPU-new")])
    monkeypatch.setattr(session, "probe", lambda **kw: next(results))
    with session.GPUMemorySession() as monitor:
        pass
    assert monitor.report()["status"] == "failed"


def test_gpu_background_failure_cannot_be_lost(monkeypatch):
    queried = threading.Event()
    calls = []

    def query(**kw):
        calls.append(True)
        if len(calls) > 1:
            queried.set()
            raise RuntimeError("unexpected query error")
        return observation()

    monkeypatch.setattr(session, "probe", query)
    with session.GPUMemorySession() as monitor:
        assert queried.wait(3)
    assert monitor.report()["status"] == "failed"
    assert "unexpected query" in monitor.report()["error"]


def test_gpu_history_limit_fails_closed(monkeypatch):
    monkeypatch.setattr(session, "probe", lambda **kw: observation())
    monitor = session.GPUMemorySession()
    for _ in range(600):
        monitor._sample("during_service")
    assert len(monitor.report()["observations"]) == 599
    assert "limit" in monitor.report()["error"]


def successful_case():
    return {"slots": 2, "resource_platform": "windows", "wall_seconds": 10,
            "api": {"status": "succeeded", "confirmed_run_overlap_seconds": 2},
            "resources": {"status": "complete", "final": {
                "active_processes": 0, "job_peak_commit_bytes": 100}},
            "gpu_memory": {"status": "complete", "max_observed_used_mib_by_uuid": {"GPU-test": 10}}}


def test_explicit_limits_and_equality():
    limits = {"max_case_seconds": 10, "max_windows_job_commit_bytes": 100,
              "max_gpu_used_mib_by_uuid": {"GPU-test": 10}, "require_run_overlap": True}
    workflow.validate_limits(limits, True)
    result = workflow.evaluate_case(successful_case(), limits)
    assert result["status"] == "passed"
    assert len(result["checks"]) == 4
    assert result["production_approved"] is False


@pytest.mark.parametrize("limit", [{"max_case_seconds": 9}, {"max_linux_observed_rss_bytes": 1000},
    {"max_gpu_used_mib_by_uuid": {"GPU-missing": 100}}, {"max_windows_job_commit_bytes": 99}])
def test_missing_or_exceeded_limit_fails(limit):
    assert workflow.evaluate_case(successful_case(), limit)["status"] == "failed"


@pytest.mark.parametrize("change", [
    {"api": {"status": "failed"}}, {"resources": {"status": "failed"}},
    {"gpu_memory": {"status": "partial"}}, {"error": {"message": "fail"}},
    {"resources": {"status": "complete", "final": {"active_processes": True}}},
])
def test_failed_or_missing_evidence_fails_without_thresholds(change):
    case = successful_case()
    case.update(change)
    assert workflow.evaluate_case(case, {})["status"] == "failed"


def test_linux_observed_rss_is_not_windows_commit():
    case = successful_case()
    case["resource_platform"] = "linux"
    case["resources"] = {"status": "complete", "final": {"observed_live_processes": 0},
                         "max_sampled_rss_sum_bytes": 100}
    assert workflow.evaluate_case(case, {"max_linux_observed_rss_bytes": 100})["status"] == "passed"
    assert workflow.evaluate_case(case, {"max_windows_job_commit_bytes": 100})["status"] == "failed"


@pytest.mark.parametrize("platform,wrong_limit", [
    ("windows", "max_linux_observed_rss_bytes"),
    ("linux", "max_windows_job_commit_bytes"),
])
def test_foreign_platform_metric_cannot_satisfy_limit(platform, wrong_limit):
    case = successful_case()
    case["resource_platform"] = platform
    case["resources"]["max_sampled_rss_sum_bytes"] = 1
    case["resources"]["final"]["observed_live_processes"] = 0
    result = workflow.evaluate_case(case, {wrong_limit: 1000})
    assert result["status"] == "failed"
    assert result["checks"][0]["observed"] is None
    assert wrong_limit in result["violations"]


@pytest.mark.parametrize("platform", [None, "darwin", "", "Windows"])
def test_unknown_platform_cannot_pass_with_linux_shaped_evidence(platform):
    case = successful_case()
    case["resource_platform"] = platform
    case["resources"]["final"]["observed_live_processes"] = 0
    result = workflow.evaluate_case(case, {})
    assert result["status"] == "failed"
    assert "unsupported_resource_platform" in result["violations"]


def test_overlap_required_only_for_two_slots():
    case = successful_case()
    case["api"]["confirmed_run_overlap_seconds"] = 0
    assert workflow.evaluate_case(case, {"require_run_overlap": True})["status"] == "failed"
    case["slots"] = 1
    assert workflow.evaluate_case(case, {"require_run_overlap": True})["status"] == "passed"


@pytest.mark.parametrize("limits", [{"unknown": 1}, [], {"require_run_overlap": 1},
    {"max_case_seconds": float("nan")}, {"max_case_seconds": True},
    {"max_gpu_used_mib_by_uuid": {}}, {"max_gpu_used_mib_by_uuid": {"cuda:0": 100}}])
def test_invalid_limits(limits):
    with pytest.raises(ValueError):
        workflow.validate_limits(limits, True)


def test_gpu_limit_requires_sampling():
    with pytest.raises(ValueError):
        workflow.validate_limits({"max_gpu_used_mib_by_uuid": {"GPU-test": 100}}, False)


@pytest.mark.parametrize("kwargs", [
    {"grid_sizes": [0]}, {"grid_sizes": [8, 8]}, {"grid_sizes": [257]}, {"batch_sizes": [25]},
    {"slots": [True]}, {"slots": [3]}, {"repeats": 6}, {"repeats": 0}, {"epochs": 1},
    {"timeout": float("nan")}, {"timeout": 1801}, {"device": "cuda:abc"},
    {"grid_sizes": [4, 8, 16], "batch_sizes": [1, 2], "repeats": 3},
])
def test_invalid_matrix_creates_nothing(tmp_path, kwargs):
    target = tmp_path / "new"
    with pytest.raises(ValueError):
        workflow.run_matrix(target, **kwargs)
    assert not target.exists()


def fake_execution(monkeypatch, fail=False):
    calls = []
    monkeypatch.setattr(workflow, "_resources", lambda: ("windows", SimpleNamespace(
        report=lambda: copy.deepcopy(successful_case()["resources"]))))

    def data(directory, **kw):
        directory.mkdir()
        path = directory / "order.json"
        path.write_text("{}", encoding="utf-8")
        return {"request": path}

    def verify(request, jobs, **kw):
        calls.append(kw)
        jobs.mkdir()
        (jobs / "evidence.txt").write_text("retained", encoding="utf-8")
        if fail:
            raise RuntimeError("original training error")
        return copy.deepcopy(successful_case()["api"])

    monkeypatch.setattr(workflow, "generate", data)
    monkeypatch.setattr(workflow, "verify", verify)
    return calls


def test_matrix_stops_failed_case_and_retains_all_evidence(tmp_path, monkeypatch):
    calls = fake_execution(monkeypatch, fail=True)
    target = tmp_path / "new"
    result = workflow.run_matrix(target, grid_sizes=[4, 8], repeats=2)
    assert len(calls) == 1
    assert result["planned_cases"] == 8 and result["completed_cases"] == 1
    assert result["status"] == "failed" and result["diagnostic_report_saved"]
    assert "original training" in result["cases"][0]["error"]["message"]
    assert (target / "case-000/jobs/evidence.txt").exists()
    assert json.loads((target / "report.json").read_text(encoding="utf-8")) == result
    assert (target / "config.json").exists()


def test_matrix_repeats_all_cases_and_refuses_existing_directory(tmp_path, monkeypatch):
    calls = fake_execution(monkeypatch)
    target = tmp_path / "new"
    result = workflow.run_matrix(target, slots=[1], repeats=2)
    assert result["status"] == "succeeded" and len(calls) == 2
    with pytest.raises(FileExistsError):
        workflow.run_matrix(target)
    assert len(calls) == 2


def test_limit_failure_stops_subsequent_cases(tmp_path, monkeypatch):
    calls = fake_execution(monkeypatch)
    result = workflow.run_matrix(tmp_path / "new", limits={"max_windows_job_commit_bytes": 1})
    assert len(calls) == 1
    assert result["status"] == "failed"
    assert result["cases"][0]["api"]["status"] == "succeeded"


def test_disk_failure_does_not_hide_training_failure(tmp_path, monkeypatch):
    fake_execution(monkeypatch, fail=True)
    original = workflow._write

    def fail(path, value):
        if path.name == "report.json":
            raise OSError("disk full")
        return original(path, value)

    monkeypatch.setattr(workflow, "_write", fail)
    result = workflow.run_matrix(tmp_path / "new")
    assert not result["diagnostic_report_saved"]
    assert "disk full" in result["diagnostic_write_error"]
    assert "original training" in result["cases"][0]["error"]["message"]


def test_cli_json_failure_and_exit(tmp_path, capsys):
    assert workflow.main(["--output-dir", str(tmp_path), "--epochs", "1"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "failed" and result["production_approved"] is False


def test_configurable_dataset_preserves_contract(tmp_path):
    paths = generate(tmp_path / "data", grid_size=6, batch_size=3)
    with np.load(paths["dataset"]) as arrays:
        assert arrays["train_grids"].shape == (24, 2, 6, 6)
        np.testing.assert_allclose(arrays["test_targets"], arrays["test_grids"].mean(axis=(2, 3)), rtol=1e-6)
    request = json.loads(paths["request"].read_text(encoding="utf-8"))
    parameters = request["recipe_snapshot"]["nodes"][0]["parameters"]
    assert parameters["grid_height"] == 6 and parameters["batch_size"] == 3


@pytest.mark.parametrize("kwargs", [{"grid_size": True}, {"grid_size": 257}, {"batch_size": 0}])
def test_invalid_dataset_scale_before_writes(tmp_path, kwargs):
    target = tmp_path / "new"
    with pytest.raises(ValueError):
        generate(target, **kwargs)
    assert not target.exists()
