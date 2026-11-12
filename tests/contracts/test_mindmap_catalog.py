"""Keep the handoff mind map aligned with the registered algorithm inventory."""

import json
from html.parser import HTMLParser
from pathlib import Path

from dsnnml.domain.component_registry import component_catalog

PAGE = Path(__file__).resolve().parents[2] / "design/思维导图_DSNNML产品设计.html"


class MindMap(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.components = []
        self.states = []
        self.ids = []
        self.links = []
        self.branches = []
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.components.extend(attrs.get("data-components", "").split())
        if "data-state" in attrs:
            self.states.append(attrs["data-state"])
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag == "a":
            self.links.append(attrs["href"])
        if tag == "details":
            self.branches.append(attrs["id"])


def test_mindmap_covers_each_registered_component_once():
    html = PAGE.read_text(encoding="utf-8")
    page = MindMap(html)
    assert len(page.components) == len(set(page.components))
    assert set(page.components) == {item.component for item in component_catalog()}
    assert f"{len(component_catalog())} 个预置组件" in html
    assert "旧 YAML 接口保留" not in html
    contracts = json.loads((PAGE.parents[1] / "contracts/dataset-contracts.json").read_text(encoding="utf-8"))
    assert f'{len(contracts["contracts"])} 类版本化输入合同' in html
    assert "模态补偿仅本Run或直接来源CPU恢复" in html


def test_mindmap_statuses_and_links_are_explicit_and_valid():
    html = PAGE.read_text(encoding="utf-8")
    page = MindMap(html)
    assert set(page.states) == {"done", "partial", "todo", "library", "verify", "external"}
    assert len(page.ids) == len(set(page.ids))
    assert len(page.branches) == 9
    for link in page.links:
        if link.startswith("#"):
            assert link[1:] in page.ids
        else:
            assert (PAGE.parent / link).is_file()
    for boundary in ("不外推任意退出", "不等于生产批准", "父进程丢失后接管",
                     "外部职责不计入", "库已有", "长时递推"):
        assert boundary in html
    assert '<script src=' not in html  # The handoff artifact works offline.


def test_mindmap_temporal_progress_does_not_regress_to_historical_status():
    html = PAGE.read_text(encoding="utf-8")
    assert "普通新训练仅完成阶段复用" not in html
    assert "公开组合生产仍待接通" not in html
    assert "JointTemporalField / SAC 中途续训" not in html
    assert "不支持候选、fresh重训入口" not in html
    assert "不支持候选/GPU/batch恢复" not in html
    assert "checkpoint_interval_steps完整交互步" in html
    assert "CNN/LSTM/Transformer/GNN/SAC受控内部架构" in html
    for current in ("epochs≤256且batch_size≤1024", "共享Adam/POD/尺度/初始参照",
                    "FieldSurrogate 增量候选", "架构定义与派生组件", "当前完整版本验收未完成"):
        assert current in html


def test_mindmap_productized_tools_keep_their_actual_limits():
    html = PAGE.read_text(encoding="utf-8")
    for obsolete in ("恢复准入尚未开放", "生产策略、入口未接通", "统一报告与用户入口待接",
                     "尚未接入生产配方与运行时"):
        assert obsolete not in html
    for current in ("CNN同结构CPU EWC", "受监督CPU直接失败来源", "有界HTTP规划/评估",
                    "最近响应重放", "显式持久目录", "无已有外部会话接管"):
        assert current in html
