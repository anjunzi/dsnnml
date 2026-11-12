"""Preparation gate failures; successful numeric imports use real worker tests."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from dsnnml.service.tpe_retry_preparation import prepare_tpe_retry_dispatch
from dsnnml.service.tpe_retry_reservation import FIELD, reserve_tpe_retry
from tests.service.test_tpe_retry_reservation import prepared


@pytest.mark.parametrize("fault", ["changed_plan", "inspection_failure"])
def test_failed_preparation_consumes_gate_and_settles_time(tmp_path, monkeypatch, fault):
    repository, child = prepared(tmp_path, monkeypatch)
    reserved = reserve_tpe_retry(repository, tmp_path, "root", child["job_id"])
    clock = [0.]
    def advance():
        clock[0] += .01
        return clock[0]
    monkeypatch.setattr("dsnnml.service.tpe_cnn_execution.time.monotonic", advance)

    def invalid(*args, **kwargs):
        if fault == "inspection_failure":
            raise ValueError("source inspection failed")
        return {**reserved["plan"], "planned_reserved_epochs": 99}

    monkeypatch.setattr("dsnnml.service.tpe_retry_preparation.plan_tpe_retry", invalid)
    with pytest.raises(ValueError):
        prepare_tpe_retry_dispatch(repository, tmp_path, "root", child["job_id"])
    state = repository.get_run(child["job_id"])[FIELD]
    assert state["phase"] == "preparation_failed"
    assert state["preparation_elapsed_seconds"] > 0
    assert state["charged_seconds"] > reserved["charged_seconds"]
    assert state["remaining_seconds"] < reserved["remaining_seconds"]
    assert not (tmp_path / child["job_id"] / "tpe").exists()
    repository.upsert_run(child)
    assert repository.get_run(child["job_id"])[FIELD] == state
    with pytest.raises(ValueError, match="unused reserved"):
        prepare_tpe_retry_dispatch(repository, tmp_path, "root", child["job_id"])


def test_preparation_claim_competition_has_only_one_inspector(tmp_path, monkeypatch):
    repository, child = prepared(tmp_path, monkeypatch)
    reserve_tpe_retry(repository, tmp_path, "root", child["job_id"])
    observed = []

    def reject(*args, **kwargs):
        observed.append(True)
        raise ValueError("injected inspection failure")

    monkeypatch.setattr("dsnnml.service.tpe_retry_preparation.plan_tpe_retry", reject)

    def attempt():
        with pytest.raises(ValueError):
            prepare_tpe_retry_dispatch(repository, tmp_path, "root", child["job_id"])

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: attempt(), range(2)))
    assert observed == [True]
    assert repository.get_run(child["job_id"])[FIELD]["phase"] == "preparation_failed"
