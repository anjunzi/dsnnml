"""Keep the handoff mind map aligned with the registered algorithm inventory."""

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
    page = MindMap(PAGE.read_text(encoding="utf-8"))
    assert len(page.components) == len(set(page.components))
    assert set(page.components) == {item.component for item in component_catalog()}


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
    for boundary in ("恢复准入尚未开放", "不等于生产批准", "父进程丢失后接管",
                     "外部职责不计入", "库已有", "长时递推"):
        assert boundary in html
    assert '<script src=' not in html  # The handoff artifact works offline.
