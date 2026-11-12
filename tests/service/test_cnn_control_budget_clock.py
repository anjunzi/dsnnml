"""Monotonic and persistent-authority clock checks; no training or sleeping."""

import pickle
from copy import copy, deepcopy

import pytest

from dsnnml.service import cnn_control_budget_clock as clocks
from dsnnml.service.cnn_control_budget import FIELD
from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from tests.service.test_cnn_control_budget import reserve, setup


def running(tmp_path, monkeypatch):
    repo, plan = setup(tmp_path)
    reservation = reserve(repo, plan)
    ticks = [100000000000]
    monkeypatch.setattr(clocks.time, "monotonic_ns", lambda: ticks[0])
    clock = clocks.start_control_budget_clock(repo, reservation)
    return repo, reservation, clock, ticks


def test_countdown_uses_fixed_deadline_and_cannot_restart(tmp_path, monkeypatch):
    repo, reservation, clock, ticks = running(tmp_path, monkeypatch)
    assert clock() == 10.
    ticks[0] += 1250000000
    assert clock() == 8.75 and clock.elapsed_seconds() == 1.25
    before = repo.get_run("root")
    with pytest.raises(OrderConflictError, match="already consumed"):
        clocks.start_control_budget_clock(ProductionOrderRepository(tmp_path), reservation)
    assert repo.get_run("root") == before
    ticks[0] += 8750000000
    assert clock() == 0.
    assert repo.get_run("root")[FIELD]["active"] == "op.1"  # expiry is not stopped proof
    ticks[0] += 1000000000
    assert clock() == 0.


@pytest.mark.parametrize("status", ["failed", "completed", "canceled"])
def test_terminal_run_cannot_keep_using_clock(tmp_path, monkeypatch, status):
    repo, _, clock, _ = running(tmp_path, monkeypatch)
    repo.upsert_run({**repo.get_run("root"), "status": status})
    with pytest.raises(OrderConflictError, match="no longer active"):
        clock()


@pytest.mark.parametrize("fault", ["identity", "state", "charged", "order"])
def test_changed_authority_rejected_without_new_budget(tmp_path, monkeypatch, fault):
    repo, _, clock, _ = running(tmp_path, monkeypatch)
    root = repo.get_run("root")
    if fault == "identity":
        root[FIELD]["operations"]["op.1"]["request_sha256"] = "b" * 64
    elif fault == "state":
        root[FIELD]["operations"]["op.1"]["state"] = "closed_without_start"
        root[FIELD]["active"] = None
    elif fault == "charged":
        root[FIELD]["charged_ms"] = 0
    else:
        root[FIELD]["binding"]["order_sha256"] = "b" * 64
    with repo._connect() as connection:
        repo._upsert_run(connection, root)
    with pytest.raises(ValueError):
        clock()
    assert repo.get_run("root") == root


def test_backward_clock_and_other_process_rejected(tmp_path, monkeypatch):
    _, _, clock, ticks = running(tmp_path, monkeypatch)
    ticks[0] -= 1
    with pytest.raises(ValueError, match="backward"):
        clock()
    ticks[0] += 1
    original_pid = clocks.os.getpid()
    monkeypatch.setattr(clocks.os, "getpid", lambda: original_pid + 1)
    with pytest.raises(OrderConflictError, match="another process"):
        clock()


@pytest.mark.parametrize("duplicate", [copy, deepcopy, pickle.dumps])
def test_clock_is_not_copyable_or_a_serializable_lease(tmp_path, monkeypatch, duplicate):
    _, _, clock, _ = running(tmp_path, monkeypatch)
    with pytest.raises(TypeError, match="serialized or copied"):
        duplicate(clock)


def test_authority_io_time_is_not_free(tmp_path, monkeypatch):
    repo, plan = setup(tmp_path)
    reservation = reserve(repo, plan, seconds=1)
    times = iter([100000000000, 100000000000, 102000000000])
    monkeypatch.setattr(clocks.time, "monotonic_ns", lambda: next(times))
    with pytest.raises(TimeoutError, match="before execution"):
        clocks.start_control_budget_clock(repo, reservation)
    assert repo.get_run("root")[FIELD]["operations"]["op.1"]["state"] == "started"
    assert repo.get_run("root")[FIELD]["charged_ms"] == 1000


def test_actual_monotonic_clock_without_sleep_or_training(tmp_path):
    repo, plan = setup(tmp_path)
    clock = clocks.start_control_budget_clock(repo, reserve(repo, plan))
    first = clock()
    second = clock()
    assert 0 < second <= first <= 10
    assert clock.elapsed_seconds() >= 0


def test_existing_cnn_controller_reads_real_budget_owner(tmp_path, monkeypatch):
    from dsnnml.service.cnn_control import CNNControlSession
    from dsnnml.service.cnn_control_plan import read_control_plan
    from dsnnml.training.control_policy import FixedLearningRatePolicy
    from dsnnml.training.parameter_control import LearningRateControl
    from tests.service.test_cnn_control_preview import source

    _, _, clock, ticks = running(tmp_path, monkeypatch)
    raw, plan = source()
    value = read_control_plan(plan)
    initial = LearningRateControl(**value["initial"])
    ref = value["policy_reference"]
    identity = {"run_id": "root", "node_id": "cnn", "candidate_id": "root",
                **{key: ref[key] for key in ("policy_id", "policy_version", "policy_sha256")}}
    policy = FixedLearningRatePolicy(raw, identity, target_component="CNNFieldEncoder",
        target_architecture_sha256=ref["architecture_sha256"], initial_control=initial)
    controller = CNNControlSession(initial, policy, clock)
    assert controller.check_budget() == 10
    ticks[0] += 11000000000
    with pytest.raises(TimeoutError, match="exhausted"):
        controller.check_budget()
