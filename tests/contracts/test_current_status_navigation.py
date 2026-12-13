"""Current entry navigation must not turn historical receipts into authorization."""
import hashlib
from pathlib import Path

import pytest

from scripts.audit_documentation import documents, render, role

ROOT = Path(__file__).resolve().parents[2]
ENTRY_POINTS = (
    "CODEX_RECONCILIATION.md", "README.md", "contracts/README.md",
    "design/BASE-03b_安装交付一致性.md", "design/当前推进计划-20261124.md",
    "design/文档清单与维护规则.md", "design/未完成开发与待确认清单.md",
    "design/模型效果基准落地.md", "design/算法服务演进计划.md",
    "design/评审回流开发与验收手册.md", "design/阶段收敛与Git审查清单-20261128.md",
    "design/项目当前状态与交付基线.md",
)
ARCHIVES = (
    ("未完成开发与待确认清单", "6b54497254c77e08d438d062960a6ce2e0b372cc42b3d4b092e572b852ad9f94",
     "70ccd453d8d30121705ba7fc38b0bfee0e5a576871dd4413dab6856122c92230"),
    ("算法服务演进计划", "64b016bb4214dd49c491fae6143364cac06a97221952d1030a4919cc2653faca",
     "6c6a02454c34ef49ec05cbd2e04500689782d679bebec193149fc8bf81ebe07a"),
    ("项目当前状态与交付基线", "51485dc850bb713d58c48b7dcf366926703dd92a5571b643bb01b393760697b9",
     "bd9c993efb9bfcd88d75939efff95626f49af402abfd17a00ad61f4c3b9eb905"),
)


@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_current_navigation_precedes_long_history(name):
    content = (ROOT / name).read_text(encoding="utf-8")
    lead = "\n".join(content.splitlines()[:12])
    if name == "design/当前推进计划-20261124.md":
        assert "唯一执行队列" in lead
    else:
        assert "当前推进计划-20261124.md" in lead


@pytest.mark.parametrize("stem,lead_sha,body_sha", ARCHIVES)
def test_converged_heads_preserve_prior_text_and_history(stem, lead_sha, body_sha):
    content = (ROOT / "design" / (stem + ".md")).read_text(encoding="utf-8")
    current, history = content.split("## 历史记录与专题台账（不作为当前执行队列）", 1)
    assert len(current.splitlines()) <= 35
    archived = history.split("<!-- d77-preserved-entry-start -->\n", 1)[1]
    lead, body = archived.split("<!-- d77-preserved-entry-end -->", 1)
    assert hashlib.sha256(lead.encode("utf-8")).hexdigest() == lead_sha
    assert hashlib.sha256(body.encode("utf-8")).hexdigest() == body_sha


def test_generated_index_routes_to_queue_and_labels_historical_ledgers():
    assert (ROOT / "design/文档清单与维护规则.md").read_text(encoding="utf-8") == render(documents())
    for name in ("CODEX_RECONCILIATION.md", "design/BASE-03b_安装交付一致性.md",
                 "design/阶段收敛与Git审查清单-20261128.md"):
        kind, guidance = role(ROOT / name)
        assert "台账" in kind and "当前推进计划" in guidance


def test_handbook_uses_py38_and_retains_historical_result_boundary():
    content = (ROOT / "design/评审回流开发与验收手册.md").read_text(encoding="utf-8")
    assert ".venv312" not in content
    for module in ("run_online_drift_example", "run_online_observation_example",
                   "run_pod_identification_example", "run_pod_projection_example"):
        assert (ROOT / "scripts" / (module + ".py")).is_file()
        assert module in content
    assert "历史32项" in content and "不代表本批重跑" in content
    assert "Python3.8.20" in content


def test_contract_navigation_distinguishes_current_and_retired_runtime():
    content = (ROOT / "contracts/README.md").read_text(encoding="utf-8")
    assert "| v1 | 预置或受控自定义`LSTMBlackbox`" in content
    assert "历史运行时迁移（2026-11-22，已停用）" in content
    assert "基础`3.0`/扩展`3.1`" in content


def test_confirmed_retry_policy_is_distinct_from_deployment_approval():
    for name in ("项目当前状态与交付基线", "未完成开发与待确认清单", "算法服务演进计划"):
        content = (ROOT / "design" / (name + ".md")).read_text(encoding="utf-8")
        current = content.split("## 历史记录与专题台账（不作为当前执行队列）", 1)[0]
        assert "epoch" in current and "不静默重训" in current
        assert "交付版本.txt" in current and "独立复核" in current
        assert "review_required" in current and "不自动" in current
