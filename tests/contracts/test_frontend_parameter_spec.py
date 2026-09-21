"""Frontend documentation must not silently omit new catalog parameters."""

import json
from pathlib import Path

from dsnnml.domain.component_registry import component_catalog
from dsnnml.service.acceptance import acceptance_metric_catalog

ROOT = Path(__file__).resolve().parents[2]


def test_frontend_parameter_inventory_matches_catalog():
    spec = json.loads((ROOT / "design/前端参数清单.json").read_text(encoding="utf-8"))
    sections = {item["component"]: item for item in spec["components"]}
    catalog = component_catalog()
    assert len(sections) == len(spec["components"]) == len(catalog)
    for component in catalog:
        rows = sections[component.component]["rows"]
        assert len(rows) == len(component.parameter_types)
        assert {row["parameter"] for row in rows} == set(component.parameter_types)
        for row in rows:
            key = row["parameter"]
            assert row["type"] == component.parameter_types[key]
            for field in ("name_zh", "range", "default_value", "recommended_value", "description_zh", "path", "display", "control"):
                assert isinstance(row[field], str) and row[field].strip()
                assert "\ufffd" not in row[field]
            if key in component.default_parameters:
                # Joint optional defaults are labeled as runtime-derived.
                default = row["default_value"].split("（运行时）")[0]
                assert json.loads(default) == component.default_parameters[key]
    actual = acceptance_metric_catalog()["metrics"]
    assert {row["metric"] for row in spec["acceptance_metrics"]} == {row["metric"] for row in actual}
    for metric in actual:
        row = next(row for row in spec["acceptance_metrics"] if row["metric"] == metric["metric"])
        assert all(row[key] == value for key, value in metric.items())


def test_frontend_document_explains_modes_and_recommendations():
    text = (ROOT / "design/前端参数配置规范.md").read_text(encoding="utf-8")
    count = sum(len(item.parameter_types) for item in component_catalog())
    assert f"全部 {count} 个目录顶层参数" in text
    for phrase in ("参数推荐值", "metadata.temporal_data", "search_space.channels",
                   "assessment.retention_data", "criterion_id", "weight_strategy",
                   "不自动代填", "2^64", "16..4096", "不修改任何训练默认"):
        assert phrase in text
    for component in component_catalog():
        assert "### " + component.component + " · " in text
