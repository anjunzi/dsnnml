from __future__ import annotations

import subprocess
import sys

import pytest

from scripts._linux_process_resources import OwnedLinuxResources, parse_stat


def proc(root, pid, *, ppid=1, birth=100, user=20, rss=3, children="", state="S"):
    path = root / str(pid)
    path.mkdir(exist_ok=True)
    values = ["0"] * 22
    values[0], values[1], values[11], values[12] = state, str(ppid), str(user), "10"
    values[19], values[21] = str(birth), str(rss)
    (path / "stat").write_text(f"{pid} (name with ) brackets) " + " ".join(values), encoding="utf-8")
    task = path / "task" / str(pid)
    task.mkdir(parents=True, exist_ok=True)
    (task / "children").write_text(children, encoding="utf-8")


def monitor(root):
    return OwnedLinuxResources(root, clock_ticks=100, page_size=4096)


def test_tree_counts_distinct_children_across_threads_and_retains_orphans(tmp_path):
    proc(tmp_path, 10, children="11")
    proc(tmp_path, 11, ppid=10, birth=110, user=30)
    other = tmp_path / "10/task/99"
    other.mkdir()
    (other / "children").write_text("11", encoding="utf-8")
    proc(tmp_path, 999, user=9999, rss=9999)  # Unrelated, must never count.
    item = monitor(tmp_path)
    item.bind(10)
    assert item.report()["final"]["sampled_rss_sum_bytes"] == 6 * 4096
    assert item.report()["final"]["observed_cpu_user_seconds"] == 0.5
    (tmp_path / "10/stat").unlink()
    proc(tmp_path, 11, ppid=1, birth=110, user=40)
    item.sample()
    assert item.report()["final"]["observed_live_processes"] == 1
    assert item.report()["final"]["observed_cpu_user_seconds"] == 0.6
    (tmp_path / "11/stat").unlink()
    item.finish()
    assert item.report()["status"] == "complete"
    assert item.report()["final"]["observed_live_processes"] == 0


def test_reused_pid_never_discovers_new_unrelated_children(tmp_path):
    proc(tmp_path, 10)
    item = monitor(tmp_path)
    item.bind(10)
    proc(tmp_path, 10, birth=900, children="12", user=999)
    proc(tmp_path, 12, ppid=10, birth=901)
    item.sample()
    assert item.report()["observed_identities"] == 1
    assert item.report()["final"]["observed_present_processes"] == 0


@pytest.mark.parametrize("child_ppid, child_birth", [(99, 110), (10, 50)])
def test_stale_child_link_not_counted(tmp_path, child_ppid, child_birth):
    proc(tmp_path, 10, children="11")
    proc(tmp_path, 11, ppid=child_ppid, birth=child_birth)
    item = monitor(tmp_path)
    item.bind(10)
    assert item.report()["observed_identities"] == 1


@pytest.mark.parametrize("text", ["", "10 bad", "10 (x) short", "x (name) " + "0 " * 22])
def test_invalid_stat_rejected(text):
    with pytest.raises(ValueError):
        parse_stat(text)


def test_missing_children_support_not_silently_reported_complete(tmp_path):
    proc(tmp_path, 10)
    (tmp_path / "10/task/10/children").unlink()
    item = monitor(tmp_path)
    item.bind(10)
    item.finish()
    assert item.report()["status"] == "failed"
    assert "unavailable" in item.report()["error"]


def test_permission_failure_preserves_previous_sample(tmp_path, monkeypatch):
    proc(tmp_path, 10)
    item = monitor(tmp_path)
    item.bind(10)

    def denied(pid):
        raise PermissionError("denied")

    monkeypatch.setattr(item, "_stat", denied)
    item.sample()
    item.finish()
    assert item.report()["status"] == "failed"
    assert item.report()["sample_count"] == 1


@pytest.mark.parametrize("pid", [None, 0, True, 999])
def test_missing_or_invalid_root_is_failure_not_zero_usage(tmp_path, pid):
    item = monitor(tmp_path)
    item.bind(pid)
    item.finish()
    assert item.report()["status"] == "failed"
    assert item.report()["final"] is None


def test_history_is_bounded_and_completed_monitor_stops_reading(tmp_path):
    proc(tmp_path, 10, state="Z")
    item = monitor(tmp_path)
    item.bind(10)
    for _ in range(610):
        item.sample()
    item.finish()
    before = item.report()
    item.sample()
    assert item.report() == before
    assert len(before["samples"]) == 600
    assert before["final"]["observed_live_processes"] == 0
    assert before["final"]["observed_present_processes"] == 1


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires real Linux procfs")
def test_real_linux_owned_child_reading_and_exit():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        item = OwnedLinuxResources()
        item.bind(child.pid)
        assert item.report()["status"] == "sampling", item.report()
        assert item.report()["final"]["observed_present_processes"] == 1
    finally:
        child.terminate()
        child.wait(timeout=5)
    item.finish()
    assert item.report()["final"]["observed_present_processes"] == 0
