from concurrent.futures import ThreadPoolExecutor

import pytest

from dsnnml.service.sensitivity_task_repository import (
    SensitivityTaskConflict,
    SensitivityTaskRepository,
)


def test_replay_conflict_and_reopen(tmp_path):
    path = tmp_path / "analysis.sqlite3"
    repo = SensitivityTaskRepository(path)
    task, replay = repo.submit({"source": "a"}, "key")
    assert not replay and task["status"] == "pending"
    reopened = SensitivityTaskRepository(path)
    assert reopened.submit({"source": "a"}, "key") == (task, True)
    with pytest.raises(SensitivityTaskConflict):
        repo.submit({"source": "b"}, "key")
    assert reopened.claim(task["task_id"], "worker1")
    assert not repo.claim(task["task_id"], "worker2")
    with pytest.raises(SensitivityTaskConflict):
        repo.finish(task["task_id"], "worker2", report_id="0" * 64)
    assert repo.finish(task["task_id"], "worker1", report_id="0" * 64)["status"] == "succeeded"
    assert reopened.get(task["task_id"])["report_id"] == "0" * 64


@pytest.mark.parametrize("claimed", [False, True])
def test_cancel_wins_before_terminal_commit(tmp_path, claimed):
    repo = SensitivityTaskRepository(tmp_path / "analysis.sqlite3")
    task, _ = repo.submit({}, "key")
    key = task["task_id"]
    if claimed:
        repo.claim(key, "worker")
    assert repo.cancel(key)["status"] == ("canceling" if claimed else "canceled")
    if claimed:
        final = repo.finish(key, "worker", report_id="1" * 64)
        assert final["status"] == "canceled" and final["report_id"] is None
    assert not repo.claim(key, "other")


def test_two_submissions_have_one_identity(tmp_path):
    path = tmp_path / "analysis.sqlite3"
    repo = SensitivityTaskRepository(path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: repo.submit({"source": "a"}, "shared"), range(2)))
    assert results[0][0]["task_id"] == results[1][0]["task_id"]
    assert sorted(value[1] for value in results) == [False, True]


def test_reopen_does_not_reexecute_or_reclassify_active_owner(tmp_path):
    path = tmp_path / "analysis.sqlite3"
    repo = SensitivityTaskRepository(path)
    task, _ = repo.submit({}, "key")
    repo.claim(task["task_id"], "original")
    reopened = SensitivityTaskRepository(path)
    assert reopened.get(task["task_id"])["status"] == "running"
    assert not reopened.claim(task["task_id"], "new")


def test_cancel_serialized_before_publish_does_not_write_report(tmp_path):
    repo = SensitivityTaskRepository(tmp_path / "analysis.sqlite3")
    task, _ = repo.submit({}, "key")
    key = task["task_id"]
    repo.claim(key, "worker")
    repo.cancel(key)
    final = repo.publish(key, "worker", lambda: pytest.fail("canceled task published report"))
    assert final["status"] == "canceled" and final["report_id"] is None


def test_publication_failure_rolls_back_success_transition(tmp_path):
    repo = SensitivityTaskRepository(tmp_path / "analysis.sqlite3")
    task, _ = repo.submit({}, "key")
    key = task["task_id"]
    repo.claim(key, "worker")
    def fail():
        raise OSError("report write failed")
    with pytest.raises(OSError):
        repo.publish(key, "worker", fail)
    assert repo.get(key)["status"] == "running"
    assert repo.finish(key, "worker", error_code="REPORT_WRITE_FAILED")["status"] == "failed"
