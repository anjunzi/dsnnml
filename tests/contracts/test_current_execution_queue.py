"""Current handoff entry points must not replay archived execution queues."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_maintenance_batch_archive_keeps_exact_d176_queue():
    archive = ROOT / "design/当前推进计划_历史维护批次至D176_20261206.md"
    original = archive.read_text(encoding="utf-8").split("<!-- archived-d176-queue-below -->\n", 1)[1]
    assert len(original.splitlines()) == 139
    assert hashlib.sha256(original.encode("utf-8")).hexdigest() == "e5365bfdad3eab23fd6bf359b74d3df86f665dfbf7e7ad601f93f7c32b5caf3d"
    queue = (ROOT / "design/当前推进计划-20261124.md").read_text(encoding="utf-8")
    assert archive.name in queue


def test_all_status_entry_points_link_to_the_live_queue_before_history():
    for name in ("README.md", "组件开发台账.md", "CODEX_RECONCILIATION.md",
                 "dsnnml/service/README.md", "design/项目当前状态与交付基线.md",
                 "design/未完成开发与待确认清单.md", "design/模型架构设计能力对照.md",
                 "design/BASE-03b_安装交付一致性.md"):
        lead = (ROOT / name).read_text(encoding="utf-8").splitlines()[:10]
        assert "当前推进计划-20261124.md" in "\n".join(lead), name


def test_current_queue_separates_remaining_work_from_completed_scope():
    queue = (ROOT / "design/当前推进计划-20261124.md").read_text(encoding="utf-8")
    assert len(queue.splitlines()) <= 140
    for item in ("P0-1", "P0-2", "P1-1", "P1-2", "P2", "P3"):
        assert item in queue
    for text in ("准备失败", "服务进程退出", "连续多代", "不静默重训",
                 "Linux TPE暂停", "WIN01待审", "FMU暂缓", "3.12仅留存"):
        assert text in queue
    assert "当前推进计划_历史至20261128.md" in queue
    for name in ("项目当前状态与交付基线", "算法服务演进计划", "未完成开发与待确认清单"):
        content = (ROOT / "design" / (name + ".md")).read_text(encoding="utf-8")
        current, history = content.split("## 历史记录与专题台账（不作为当前执行队列）", 1)
        assert "当前推进计划-20261124.md" in current
        assert "2026-11-28" in current and "P0-1" in current and "P1-1" in current
        assert "Linux TPE暂停" in current and "WIN01待审" in current and "FMU暂缓" in current
        assert history.strip()


def test_archived_queue_keeps_full_prior_text():
    archive = ROOT / "design/当前推进计划_历史至20261128.md"
    content = archive.read_text(encoding="utf-8")
    original = content.split("<!-- archived-original-below -->\n", 1)[1]
    assert len(original.splitlines()) == 1114
    assert hashlib.sha256(original.encode("utf-8")).hexdigest() == "c58d1547c89c6927d4c7bbebf42c5c533d04c4be9bd5e25a6f111b3e7d185498"


def test_batch_archive_keeps_exact_preconvergence_queue():
    archive = ROOT / "design/当前推进计划_批次证据至20261129.md"
    original = archive.read_text(encoding="utf-8").split("<!-- archived-batches-below -->\n", 1)[1]
    assert len(original.splitlines()) == 85
    assert hashlib.sha256(original.encode("utf-8")).hexdigest() == "17394beb21fe13f39f0a8716dd016524afe8947e1a69ed6e34ed50e779fe7979"
    queue = (ROOT / "design/当前推进计划-20261124.md").read_text(encoding="utf-8")
    assert archive.name in queue
