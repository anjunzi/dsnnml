"""Tiny scalar callbacks only: no model training or capacity benchmark."""

import multiprocessing
import os
import time
from pathlib import Path

import pytest

from dsnnml.training import parallel_hpo
from dsnnml.training.parallel_hpo import evaluate_parallel_candidates


def objective(params):
    value = params["value"]
    params["value"] = 999
    return value, os.getpid()


def failing(params):
    raise ValueError("injected candidate failure")


def slow(params):
    time.sleep(10)
    return 1


def checkpoint_objective(params, progress):
    progress()
    assert Path(params["ack"]).read_text() == "saved"
    Path(params["continued"]).write_text("continued")
    progress()
    return 1


@pytest.mark.parametrize("fail", [False, True])
def test_progress_waits_for_parent_ack_and_failure_prevents_continuation(tmp_path, fail):
    ack, continued = tmp_path / "ack", tmp_path / "continued"
    before = {p.pid for p in multiprocessing.active_children()}
    calls = []
    def record(index):
        calls.append(index)
        if fail:
            raise RuntimeError("checkpoint journal failed")
        ack.write_text("saved")
    args = dict(directions=["minimize"], max_workers=1, timeout_seconds=20, record_progress=record)
    candidates = [{"ack": str(ack), "continued": str(continued)}]
    if fail:
        with pytest.raises(RuntimeError, match="journal failed"):
            evaluate_parallel_candidates(checkpoint_objective, candidates, **args)
        assert not continued.exists()
        assert calls == [0]
    else:
        result = evaluate_parallel_candidates(checkpoint_objective, candidates, **args)
        assert result.best_value == 1 and continued.exists()
        assert calls == [0, 0]
    assert {p.pid for p in multiprocessing.active_children()} == before


def test_spawn_order_process_isolation_and_owned_candidates():
    candidates = [{"value": 2}, {"value": 1}, {"value": 3}]
    result = evaluate_parallel_candidates(objective, candidates, directions=["minimize", "maximize"],
                                          max_workers=2, timeout_seconds=20)
    assert [trial.values[0] for trial in result.trials] == [2, 1, 3]
    assert [trial.params["value"] for trial in result.trials] == [2, 1, 3]
    assert len({trial.values[1] for trial in result.trials}) == 3
    assert all(trial.values[1] != os.getpid() for trial in result.trials)
    assert candidates == [{"value": 2}, {"value": 1}, {"value": 3}]
    assert result.pareto_front


@pytest.mark.parametrize("callback,seconds,error", [(failing, 20, ValueError), (slow, .5, TimeoutError)])
def test_failure_or_timeout_never_returns_partial_result_or_leaks(callback, seconds, error):
    before = {p.pid for p in multiprocessing.active_children()}
    with pytest.raises(error):
        evaluate_parallel_candidates(callback, [{}, {}], directions=["minimize"],
                                     max_workers=2, timeout_seconds=seconds)
    assert {p.pid for p in multiprocessing.active_children()} == before


def test_invalid_request_and_pre_cancellation_start_no_workers():
    before = {p.pid for p in multiprocessing.active_children()}
    with pytest.raises(ValueError):
        evaluate_parallel_candidates(objective, [{}], directions=["minimize"], max_workers=True, timeout_seconds=1)
    def cancelled():
        raise RuntimeError("cancelled")
    with pytest.raises(RuntimeError, match="cancelled"):
        evaluate_parallel_candidates(objective, [{}], directions=["minimize"], max_workers=1,
                                     timeout_seconds=10, check_cancelled=cancelled)
    assert {p.pid for p in multiprocessing.active_children()} == before


def test_cleanup_failure_does_not_skip_other_owned_workers(monkeypatch):
    attempted = []
    def release(process, reader):
        attempted.append(process)
        if process == "first":
            raise OSError("injected handle failure")
    monkeypatch.setattr(parallel_hpo, "_release", release)
    active = {"reader1": ("first", 0), "reader2": ("second", 1)}
    with pytest.raises(RuntimeError, match="cleanups failed") as error:
        parallel_hpo._release_all(active)
    assert attempted == ["first", "second"]
    assert isinstance(error.value.__cause__, OSError)
    assert active == {"reader1": ("first", 0)}


def test_parent_lifecycle_hooks_reserve_before_results_and_own_evidence():
    starts, records = [], []
    parent = os.getpid()
    def reserve(index):
        assert os.getpid() == parent
        starts.append(index)
    def record(index, values):
        assert os.getpid() == parent and index in starts
        records.append(index)
        values[0] = 999
    result = evaluate_parallel_candidates(objective, [{"value": 3}, {"value": 2}],
        directions=["minimize", "maximize"], max_workers=2, timeout_seconds=20,
        before_start=reserve, record_result=record)
    assert starts == [0, 1] and sorted(records) == [0, 1]
    assert [trial.values[0] for trial in result.trials] == [3, 2]


@pytest.mark.parametrize("failure_phase", ["reserve", "record"])
def test_parent_hook_failure_reaps_started_workers(failure_phase):
    before = {p.pid for p in multiprocessing.active_children()}
    started = []
    def reserve(index):
        if failure_phase == "reserve" and index == 1:
            raise RuntimeError("reservation failed")
        started.append(index)
    def record(index, values):
        raise RuntimeError("evidence write failed")
    with pytest.raises(RuntimeError, match="failed"):
        evaluate_parallel_candidates(objective, [{"value": 3}, {"value": 2}],
            directions=["minimize", "maximize"], max_workers=2, timeout_seconds=20,
            before_start=reserve, record_result=record)
    assert started == ([0] if failure_phase == "reserve" else [0, 1])
    assert {p.pid for p in multiprocessing.active_children()} == before


def test_cancellation_after_reservation_does_not_spawn(monkeypatch):
    reserved = []
    def forbidden_start(self):
        raise AssertionError("reservation cancellation must prevent spawn")
    monkeypatch.setattr(multiprocessing.context.SpawnProcess, "start", forbidden_start)
    def cancel():
        if reserved:
            raise RuntimeError("cancel after durable reservation")
    with pytest.raises(RuntimeError, match="cancel after"):
        evaluate_parallel_candidates(objective, [{"value": 1}], directions=["minimize"],
            max_workers=1, timeout_seconds=20, before_start=reserved.append, check_cancelled=cancel)
    assert reserved == [0]


@pytest.mark.parametrize("fail", [False, True])
def test_cleanup_receipts_follow_real_handle_exit(fail):
    receipts = []
    def observe(values):
        assert not multiprocessing.active_children()
        receipts.extend(values)
    if fail:
        with pytest.raises(ValueError, match="candidate failed"):
            evaluate_parallel_candidates(failing, [{}, {}], directions=["minimize"],
                max_workers=2, timeout_seconds=20, record_cleanup=observe)
    else:
        evaluate_parallel_candidates(objective, [{"value": 1}, {"value": 2}],
            directions=["minimize", "maximize"], max_workers=2, timeout_seconds=20, record_cleanup=observe)
    assert sorted(item["candidate"] for item in receipts) == [0, 1]
    assert all(type(item["exitcode"]) is int and item["pid"] != os.getpid() for item in receipts)


def test_cleanup_failure_does_not_publish_stopped_receipts(monkeypatch):
    observed = []
    def failed_cleanup(active):
        assert not active
        raise RuntimeError("injected cleanup failure")
    monkeypatch.setattr(parallel_hpo, "_release_all", failed_cleanup)
    def cancel():
        raise RuntimeError("cancel before spawn")
    with pytest.raises(RuntimeError, match="cleanup failure"):
        evaluate_parallel_candidates(objective, [{"value": 1}], directions=["minimize"],
            max_workers=1, timeout_seconds=20, check_cancelled=cancel, record_cleanup=observed.extend)
    assert observed == []
