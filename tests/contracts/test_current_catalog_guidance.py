"""Guard current guidance against source catalog and deployment boundary drift."""
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def text(path):
    return (ROOT / path).read_text(encoding="utf-8")


def section(content, start, end):
    return content.split(start, 1)[1].split(end, 1)[0]


def component_layers():
    tree = ast.parse(text("tests/contracts/test_shape_coverage.py"))
    return {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"MODEL_COMPONENTS", "GRAPH_ONLY_COMPONENTS"}}


def execution_shapes():
    tree = ast.parse(text("dsnnml/domain/execution.py"))
    enum = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ExecutionShape")
    return {ast.literal_eval(node.value) for node in enum.body if isinstance(node, ast.Assign)}


def test_single_model_shape_table_includes_every_declared_component():
    guide = text("design/模型架构设计能力对照.md")
    body = section(guide, "### 0.1", "### 0.2")
    rows = [name for name in re.findall(r"^\| (\w+) \|", body, re.MULTILINE) if name != "component"]
    assert set(rows) == component_layers()["MODEL_COMPONENTS"]
    assert len(rows) == len(set(rows))
    assert "15项由单模型接口解释" in guide


def test_production_shape_table_matches_execution_enum():
    guide = text("design/模型架构设计能力对照.md")
    body = section(guide, "| execution_shape |", "### 0.3")
    rows = re.findall(r"^\| (\w+) \|", body, re.MULTILINE)
    assert set(rows) == execution_shapes()
    assert len(rows) == len(set(rows))


def test_ledger_current_counts_match_catalog_inputs():
    layers = component_layers()
    components = len(layers["MODEL_COMPONENTS"] | layers["GRAPH_ONLY_COMPONENTS"])
    datasets = len(json.loads(text("contracts/dataset-contracts.json"))["contracts"])
    expected = f"当前{components}个production目录条目、{len(execution_shapes())}类执行方式、{datasets}类输入合同"
    assert expected in text("组件开发台账.md")


def test_service_flow_uses_whole_order_preflight_and_both_readiness_fields():
    guide = text("dsnnml/service/README.md")
    for start, end in (("## 1. 接口优先级", "## 2."), ("## 3. 外部平台后端接入主流程", "## 4.")):
        body = section(guide, start, end)
        assert body.index("POST /production-orders/validate") < body.index("POST /production-orders`" if start.startswith("## 1.") else "POST /production-orders\n")
        assert "valid=true" in body and "submission_ready=true" in body


def test_service_runtime_and_storage_instructions_are_scoped():
    guide = text("dsnnml/service/README.md")
    assert "HTTP/S3 等远程 URI 只登记" not in guide
    assert "S3生产输入接入指南.md" in guide and "固定版本" in guide
    assert "127.0.0.1:${DSNNML_PORT:-8080}:8080" in guide
    startup = section(guide, "## 2. 启动", "## 3.")
    assert "pip install -e" not in startup
    assert ".venv38" in startup and "锁定" in startup
    testing = guide.split("## 11. 测试", 1)[1]
    assert "副作用" in testing and "Linux TPE" in testing


def test_workflows_do_not_claim_every_retry_is_strictly_implemented():
    workflow = text("sample_data/WORKFLOWS.md")
    assert "两类epoch" in workflow and "D-83" in workflow and "HTTP拒绝" in workflow
    image = text("sample_data/minimal_image_classifier/README.md")
    assert "valid:true" in image and "submission_ready:true" in image


def test_historical_image_todo_routes_to_completed_successor_evidence():
    history = text("design/P0图像接入并行差异核对-20261128.md")
    lead = "\n".join(history.splitlines()[:14])
    assert "D-10" in lead and "D-11" in lead and "历史" in lead


def test_split_delivery_does_not_reactivate_old_packaging_authority():
    guide = text("deployment/docker/SPLIT_DELIVERY.md")
    assert "本轮用户确认生成两包" not in guide
    assert "以下生成两包授权仅属于2026-11-13/14历史阶段" in guide


def test_cache_descriptions_do_not_authorize_silent_explicit_retry():
    guide = text("dsnnml/service/README.md")
    assert "升级后允许重训" not in guide
    assert "运行从 epoch 1 重新开始" not in guide
    assert "无有效候选时正常重算" not in guide
    assert "不覆盖显式严格retry" in guide
    assert "两类epoch执行器已统一严格来源拒绝" in guide
