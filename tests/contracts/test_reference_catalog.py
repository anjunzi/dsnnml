"""Source-derived reference catalog coverage; no runtime or model imports."""

import ast
import json

from scripts.build_reference_catalog import OUTPUT, ROOT, SOURCE, build


def test_reference_catalog_matches_source_and_preserves_design_boundaries():
    generated = build()
    assert OUTPUT.read_text(encoding="utf-8") == generated
    payload = generated.split("const catalog = ", 1)[1].split("; if(typeof module", 1)[0]
    catalog = json.loads(payload)
    expected = set()
    for call in ast.walk(ast.parse(SOURCE.read_text(encoding="utf-8"))):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "ComponentCapability":
            expected.add(ast.literal_eval(next(k.value for k in call.keywords if k.arg == "component")))
    items = {item["id"]: item for item in catalog["items"]}
    assert len(items) == len(catalog["items"])
    assert set(items) == expected
    html = (ROOT / "design/产品原型_DSNNML平台.html").read_text(encoding="utf-8")
    component_count = sum(item["classification"] == "component" for item in items.values())
    template_count = sum(item["classification"] == "template" for item in items.values())
    assert f"{component_count}个基础组件用法、{template_count}个固定组合模板" in html
    assert "预置2D示例" in html
    assert "受控自定义CNN已支持Conv1d/2d/3d" in html
    assert "通用TPE/多种子/组合HPO另行规划" not in html
    for name in ("ModalTruncationCompensator", "PODIdentification", "PODProjection"):
        assert items[name]["design_supported"] is False
        assert items[name]["design_fields"] == []
        assert items[name]["design_defaults"] == {}
        assert items[name]["contracts"]
        assert items[name]["runtime_validation"] == "not_run"
