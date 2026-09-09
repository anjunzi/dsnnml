from __future__ import annotations

import json
import subprocess
import threading

import pytest

from scripts import probe_cnn_capacity_matrix as matrix


@pytest.mark.parametrize("kwargs", [
    {"grid_sizes": []}, {"grid_sizes": [1]}, {"grid_sizes": [True]},
    {"grid_sizes": [513]}, {"grid_sizes": [4, 4]}, {"grid_sizes": "4"},
    {"batch_sizes": [0]}, {"batch_sizes": [49]}, {"concurrency": [0]},
    {"concurrency": [5]}, {"concurrency": [False]}, {"device": "gpu"},
    {"device": "cuda:-1"}, {"device": "cuda:１"}, {"device": None},
    {"timeout": 0}, {"timeout": float("inf")}, {"timeout": True},
    {"grid_sizes": list(range(2, 9)), "batch_sizes": [1, 2], "concurrency": [1, 2]},
])
def test_invalid_matrix_never_launches_probe(monkeypatch, kwargs):
    monkeypatch.setattr(matrix, "probe", lambda *args: pytest.fail("must not launch"))
    with pytest.raises(ValueError):
        matrix.run_matrix(**kwargs)


def test_matrix_submits_group_concurrently_and_keeps_worker_results(monkeypatch):
    barrier = threading.Barrier(2, timeout=5)

    def probe(*args):
        barrier.wait()
        return {"device": args[0], "grid_size": args[1]}

    monkeypatch.setattr(matrix, "probe", probe)
    report = matrix.run_matrix(grid_sizes=[4, 8], batch_sizes=[2], concurrency=[2])
    assert report["status"] == "succeeded"
    assert report["planned_cases"] == report["completed_cases"] == 2
    assert [case["grid_size"] for case in report["cases"]] == [4, 8]
    assert all(len(case["workers"]) == 2 for case in report["cases"])
    assert "not simultaneous" in report["limitations"]


@pytest.mark.parametrize("error, field", [
    (subprocess.TimeoutExpired("worker", 1), "timeout_seconds"),
    (subprocess.CalledProcessError(2, "worker", stderr="x" * 5000), "stderr_tail"),
    (RuntimeError("cleanup failed"), "message"),
])
def test_failure_waits_for_group_and_stops_later_cases(monkeypatch, error, field):
    calls = []

    def probe(*args):
        calls.append(args)
        raise error

    monkeypatch.setattr(matrix, "probe", probe)
    report = matrix.run_matrix(grid_sizes=[4, 8], batch_sizes=[2], concurrency=[2])
    assert report["status"] == "failed" and report["completed_cases"] == 1
    assert len(calls) == 2
    assert len(report["cases"][0]["errors"]) == 2
    assert field in report["cases"][0]["errors"][0]


def test_real_cpu_concurrent_training_matrix():
    report = matrix.run_matrix(grid_sizes=[4], batch_sizes=[4], concurrency=[2])
    if report["status"] != "succeeded":
        # An assertion's abbreviated dict repr can hide the child-process traceback.
        pytest.fail(json.dumps(report, ensure_ascii=False, indent=2))
    workers = report["cases"][0]["workers"]
    assert len(workers) == 2
    assert all(worker["result"]["scratch_cleaned"] for worker in workers)
    assert all(worker["result"]["onnx_bytes"] > 0 for worker in workers)


def test_real_matrix_failure_message_preserves_child_traceback(monkeypatch):
    report = {"status": "failed", "cases": [{"errors": [{
        "returncode": 1, "stderr_tail": "child traceback\nlast diagnostic line",
    }]}]}
    monkeypatch.setattr(matrix, "run_matrix", lambda **kw: report)
    with pytest.raises(pytest.fail.Exception) as failure:
        test_real_cpu_concurrent_training_matrix()
    assert json.loads(str(failure.value)) == report


@pytest.mark.parametrize("status, expected", [("succeeded", 0), ("failed", 1)])
def test_cli_exit_code_matches_report(monkeypatch, capsys, status, expected):
    monkeypatch.setattr(matrix.sys, "argv", ["probe"])
    monkeypatch.setattr(matrix, "run_matrix", lambda *args: {"status": status})
    assert matrix.main() == expected
    assert status in capsys.readouterr().out
