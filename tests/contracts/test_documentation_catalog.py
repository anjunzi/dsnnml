"""Keep handoff summaries tied to actual samples and runtime catalogs."""

from __future__ import annotations

import json
import re
from pathlib import Path

from dsnnml.domain.component_registry import component_catalog
from dsnnml.service.checkpoint_index import _EPOCH_COMPONENTS

ROOT = Path(__file__).resolve().parents[2]


def test_sample_readme_counts_and_coverage_match_production_orders():
    directory = ROOT / "sample_data"
    readme = (directory / "README.md").read_text(encoding="utf-8")
    orders = sorted(directory.glob("minimal_*/production_order*.json"))
    groups = {path.parent.name for path in orders}
    rows = re.findall(r"^\| `(minimal_\w+)` \| (\d+) \|", readme, re.MULTILINE)
    assert len(rows) == len(groups)
    assert {name for name, _ in rows} == groups
    for name, count in rows:
        assert int(count) == sum(path.parent.name == name for path in orders)
        assert (directory / name / "README.md").is_file()
    components = {
        node["component"] for path in orders
        for node in json.loads(path.read_text(encoding="utf-8"))["recipe_snapshot"]["nodes"]
    }
    production = {item.component for item in component_catalog(status="production")}
    # The projection sample generates pinned NPZ and its order in a fresh output
    # directory. Its actual CLI + production run is verified separately.
    projection_recipe = json.loads((ROOT / "contracts/examples/pod-projection-recipe.json").read_text(encoding="utf-8"))
    components.update(node["component"] for node in projection_recipe["nodes"])
    identification_recipe = json.loads((ROOT / "contracts/examples/pod-identification-recipe.json").read_text(encoding="utf-8"))
    components.update(node["component"] for node in identification_recipe["nodes"])
    modal_recipe = json.loads((ROOT / "contracts/examples/modal-compensation-recipe.json").read_text(encoding="utf-8"))
    components.update(node["component"] for node in modal_recipe["nodes"])
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph

    modal_graph = ModelGraph.from_dict(modal_recipe)
    assert GraphExecutionProfile.compile(modal_graph, ExecutionPlanner.build(modal_graph)).shape.value == "modal_compensation_v1"
    assert (directory / "minimal_modal_compensation/data.npz").is_file()
    assert components == production
    assert f"提供 {len(groups)} 组合成数据和 {len(orders)} 张" in readme
    assert f"全部 {len(production)} 个" in readme
    scripts = re.findall(r"scripts\\(verify_minimal_\w+\.py)", readme)
    # ND CNN reuses the CNN verifier; modal has generic HTTP/CPU acceptance.
    # A new sample group does not require another duplicate verifier script.
    assert len(scripts) == len(set(scripts))
    assert set(scripts) == {path.name for path in (ROOT / "scripts").glob("verify_minimal_*.py")}


def test_component_ledger_documents_all_epoch_components_and_data_contracts():
    ledger = (ROOT / "组件开发台账.md").read_text(encoding="utf-8")
    sac_summary = next(line for line in ledger.splitlines() if line.startswith("SAC 自定义定义"))
    assert "受控候选HTTP" in sac_summary and "配对评估已接通" in sac_summary
    assert "候选/HPO" not in sac_summary
    baseline = (ROOT / "design/项目当前状态与交付基线.md").read_text(encoding="utf-8")
    sac_row = next(line for line in baseline.splitlines() if line.startswith("| SAC 自定义设计 |"))
    assert "受控候选HTTP" in sac_row and "配对评估已接通" in sac_row
    assert "候选连续代际" in sac_row and "候选/HPO" not in sac_row
    epoch_row = next(line for line in ledger.splitlines() if line.startswith("| epoch 续训 |"))
    assert set(re.findall(r"`(\w+)`", epoch_row)) == _EPOCH_COMPONENTS
    binding_row = next(line for line in ledger.splitlines() if line.startswith("| 输入绑定 |"))
    catalog = json.loads((ROOT / "contracts/dataset-contracts.json").read_text(encoding="utf-8"))
    documented = set(re.findall(r"`([\w-]+-v\d+)`", binding_row))
    assert documented == {item["contract_id"] for item in catalog["contracts"]}


def test_current_ledger_component_rows_match_runtime_catalog():
    ledger = (ROOT / "组件开发台账.md").read_text(encoding="utf-8")
    section = ledger.split("## 1. 当前组件目录", 1)[1].split("## 2.", 1)[0]
    names = re.findall(r"^\| `(\w+)` \|", section, re.MULTILINE)
    expected = {item.component for item in component_catalog(status="production")}
    assert len(names) == len(set(names))
    assert set(names) == expected


def test_current_plan_references_only_registered_backlog_ids():
    backlog = (ROOT / "design/未完成开发与待确认清单.md").read_text(encoding="utf-8")
    plan = (ROOT / "design/算法服务演进计划.md").read_text(encoding="utf-8")
    ids = re.findall(r"^\| ([A-Z]+-\d{2}) \|", backlog, re.MULTILINE)
    assert len(ids) == len(set(ids))
    referenced = set(re.findall(r"\b[A-Z]+-\d{2}\b", plan))
    assert referenced == set(ids)


def test_architecture_design_table_matches_readonly_api(tmp_path):
    from fastapi.testclient import TestClient

    from dsnnml.domain.algorithm_definition import CONTRACTS
    from dsnnml.service.app import create_app

    def forbidden_runner(*args, **kwargs):
        raise AssertionError("documentation check must not execute a job")

    guide = (ROOT / "design/模型架构设计能力对照.md").read_text(encoding="utf-8")
    section = guide.split("## 2.", 1)[1].split("## 3.", 1)[0]
    rows = re.findall(
        r"^\| `(\w+)` \| (内部架构|派生配置) \| `([\w-]+)` \| (.+) \|$",
        section, re.MULTILINE,
    )
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden_runner)) as client:
        before = client.get("/jobs").json()
        response = client.get("/capabilities/component-designs")
        assert response.status_code == 200
        definitions = response.json()["definitions"]
        assert client.get("/jobs").json() == before
    actual = {item["base_component"]: item for item in definitions}
    assert actual["TransformerAnomalyDetector"]["hpo_supported"] is True
    assert actual["LSTMBlackbox"]["hpo_supported"] is False
    assert actual["GNNTopologyModel"]["hpo_supported"] is False
    assert "Transformer自定义路径已有受控有限搜索" in section
    assert "LSTM/Transformer/GNN 自定义路径未开放 GPU、HPO" not in section
    assert "checkpoint_interval_steps=0" in section and "正值按完整交互步" in section
    sac_description = actual["SACAgent"]["description_zh"]
    assert "checkpoint_interval_steps=0" in sac_description
    assert "正值按完整交互步" in sac_description and "不是任意算子中断点" in sac_description
    assert "不支持逐步恢复" not in sac_description
    assert len(rows) == len({row[0] for row in rows}) == len(definitions)
    assert {row[0] for row in rows} == set(actual)
    for name, category, contract, shapes in rows:
        entry = actual[name]
        assert contract == entry["contract"]
        assert set(re.findall(r"`([\w]+)`", shapes)) == set(entry["execution_shapes"])
        assert category == ("派生配置" if name in CONTRACTS else "内部架构")
        assert entry["production_training_supported"] is True
        assert entry["validation_endpoint"] == "POST /component-definitions/validate"
        assert entry["execution_parameter"] == "recipe_snapshot.nodes[].parameters.component_definition"
        if name == "SACAgent":
            assert entry["execution_shapes"] == ["sac_simulation_v1"] and not entry["hpo_supported"]
            assert entry["planning_endpoint"] == "POST /component-definitions/sac/plan"
    neural_count = sum(row[1] == "内部架构" for row in rows)
    config_count = len(rows) - neural_count
    assert f"{neural_count} 类受控神经网络架构定义 + {config_count} 类非神经网络派生配置定义" in guide
    remaining = guide.split("## 3.", 1)[1].split("## 4.", 1)[0]
    names = re.findall(r"^\| `(\w+)` \|", remaining, re.MULTILINE)
    production = {item.component for item in component_catalog(status="production")}
    assert len(names) == len(set(names))
    assert not set(names) & set(actual)
    assert set(names) | set(actual) == production
    assert f"{len(production)} 个 production 条目" in guide


def test_architecture_guide_links_and_backlog_are_current():
    path = ROOT / "design/模型架构设计能力对照.md"
    guide = path.read_text(encoding="utf-8")
    backlog = (ROOT / "design/未完成开发与待确认清单.md").read_text(encoding="utf-8")
    ids = set(re.findall(r"^\| ([A-Z]+-\d{2}) \|", backlog, re.MULTILINE))
    assert set(re.findall(r"\b[A-Z]+-\d{2}\b", guide)) <= ids
    assert "| ARCH-05 | 预置/自定义CPU候选及完整步首版阶段收敛 |" in backlog
    for target in re.findall(r"\]\(([^)]+)\)", guide):
        assert (path.parent / target.split("#", 1)[0]).is_file(), target
    ledger = (ROOT / "组件开发台账.md").read_text(encoding="utf-8")
    assert "已接通 CNN 及独立 CPU LSTM 受限首版" not in ledger
    for name in ("CNN", "LSTM", "Transformer", "GNN"):
        summary = ledger.split("单模型内部设计", 1)[1].split("\n", 1)[0]
        assert name in summary


def test_sac_documented_step_switch_matches_graph_declaration():
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.domain.recovery_capabilities import recovery_capabilities

    order = json.loads((ROOT / "sample_data/minimal_sac_simulation/production_order.local.json").read_text(encoding="utf-8"))
    graph = order["recipe_snapshot"]
    node = next(item for item in graph["nodes"] if item["component"] == "SACAgent")
    for interval, granularity in ((0, "completed_episode"), (1, "completed_step")):
        node["parameters"]["checkpoint_interval_steps"] = interval
        parsed = ModelGraph.from_dict(graph)
        report = recovery_capabilities(GraphExecutionProfile.compile(parsed, ExecutionPlanner.build(parsed)))
        declared = next(item for item in report["nodes"] if item["component"] == "SACAgent")
        assert declared["granularities"] == [granularity]
        assert report["checkpoint_eligibility"] == "not_evaluated"


def test_cnn_temporal_guide_separates_source_evidence_shape_and_batch_recovery():
    guide = (ROOT / "design/CNN-LSTM网格时序数据与接入说明.md").read_text(encoding="utf-8")
    catalog = json.loads((ROOT / "contracts/dataset-contracts.json").read_text(encoding="utf-8"))
    assert "cnn-grid-sequence-v1" in {item["contract_id"] for item in catalog["contracts"]}
    assert "GET /capabilities/dataset-contracts" in guide
    assert "共十一类" not in guide and "通用十一类" not in guide
    section = guide.split("### 来源核验与Shape字段不要混读", 1)[1].split("## 显式重新训练", 1)[0]
    snippet = json.loads(section.split("```json", 1)[1].split("```", 1)[0])
    shape = snippet["shape_validation"]
    assert shape["source_evidence"][0]["weights_verified"] is True
    assert shape["report"]["source_bindings"]["cnn"]["weights_verified"] is False
    assert shape["report"]["dispatch_authorized"] is False
    assert "submission_ready" in section and "响应节选" in section
    current = guide.split("### 前端展示与状态边界", 1)[1].split("以下4b.10", 1)[0]
    assert "checkpoint_interval_batches" in current and "batch" in current
    assert "缺少完整epoch恢复点时" not in current
    recovery = current.split("### 失败恢复与下载门禁", 1)[1]
    for state in ("running", "failed", "canceled", "succeeded"):
        assert f"`{state}`" in recovery
    assert "库级首次运行不等于公开失败续训" in recovery
    assert "不会重新更新LSTM权重" in recovery
    assert "acceptance.status=failed" in recovery and "release_approved=false" in recovery
    assert "事件不是恢复凭据" in recovery
    snippet = json.loads(recovery.split("```json", 1)[1].split("```", 1)[0])
    assert set(snippet) == {"idempotency_key"} and isinstance(snippet["idempotency_key"], str)


def test_cnn_temporal_shape_table_matches_complete_requests():
    from dsnnml.domain.graph_shapes import infer_graph_shapes

    path = ROOT / "design/CNN-LSTM网格时序数据与接入说明.md"
    guide = path.read_text(encoding="utf-8")
    section = guide.split("### 结构展示：参数归属与时序维度", 1)[1].split("## 显式重新训练", 1)[0]
    rows = re.findall(
        r"^\| \[([^]]+)\]\(([^)]+)\) \| `(\[[^]]+\])` \| (\d+) \| (\d+) \| (\d+) \|$",
        section, re.MULTILINE,
    )
    assert len(rows) == 3
    assert {label for label, *_ in rows} == {"预置Conv2d", "自定义Conv1d", "自定义Conv3d"}
    for _, target, inputs, frozen, trainable, total in rows:
        body = json.loads((path.parent / target).read_text(encoding="utf-8"))
        report = infer_graph_shapes(body["graph"], body["task_dimensions"], body["input_shapes"],
                                    source_models=body["source_models"])
        assert report["valid"], report
        assert report["input_shapes"] == {"grid_history": json.loads(inputs)}
        assert report["parameter_counts"] == {
            "trainable": int(trainable), "frozen": int(frozen), "total": int(total),
        }
        assert report["parameter_count"] == int(trainable)
        assert report["output_shapes"] == {"next_targets": [3, 2]}
        assert not report["dispatch_authorized"]
        assert not report["source_bindings"]["cnn"]["weights_verified"]
    for text in ("占位声明", "不保留原CNN预测头", "不能把三项相加", "不开放任意reshape",
                 "dispatch_authorized=false", "不读取来源权重"):
        assert text in section


def test_cnn_temporal_current_data_handoff_matches_capability(tmp_path):
    from fastapi.testclient import TestClient

    from dsnnml.domain.cnn_temporal import temporal_parameters
    from dsnnml.service.app import create_app

    guide = (ROOT / "design/CNN-LSTM网格时序数据与接入说明.md").read_text(encoding="utf-8")
    active = guide.split("以下4b.10及更早是历史记录", 1)[0]
    section = active.split("### 当前数据交付与预检清单", 1)[1].split("## 当前接入", 1)[0]
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        capability = client.get("/capabilities/cnn-temporal").json()
        assert client.get("/jobs").json()["jobs"] == []
    for key in ("max_file_bytes", "max_uncompressed_bytes", "max_frames"):
        assert f"`{key}={capability[key]}`" in section
    for dimension, shape in capability["arrays"]["grids"]["shapes_by_spatial_dimension"].items():
        assert f"| {dimension} | `[{','.join(shape)}]` |" in section
    snippet = json.loads(section.split("```json", 1)[1].split("```", 1)[0])
    params = snippet["parameters"]
    assert temporal_parameters(params) == params
    assert params["spatial_dimension"] == 3 and params["sequence_length"] == 2
    assert set(params) <= set(capability["parameters_schema"]["properties"])
    assert "POST /datasets/validate" in section and capability["validation_endpoint"] in section
    assert "encoder_data_independence_verified=false" in section
    assert "runtime_resource_admission_verified=false" in section
    assert "验证/测试不借用训练段尾部" in section


def test_current_status_documents_separate_history_and_keep_local_links():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert len(readme.splitlines()) < 100
    assert "项目说明与历史记录.md" in readme
    assert "deployment/docker/SPLIT_DELIVERY.md" in readme
    assert "当前批次74：" not in readme
    preserved = (ROOT / "项目说明与历史记录.md").read_text(encoding="utf-8")
    current, history = preserved.split("## 历史阶段快讯（非当前待办）", 1)
    assert "## 接入与分工入口" in current
    assert current.index("## 接入与分工入口") < current.index("## 当前文档与开发口径")
    # Only the live summary belongs before the navigation; old next-steps stay
    # verbatim under an explicitly historical, collapsed section.
    lead = current.split("## 接入与分工入口", 1)[0]
    assert not re.findall(r"^当前批次\d+：", lead, re.MULTILINE)
    assert "当前进入已确认第二阶段：SAFE-01 Linux监督" in lead
    assert "以下数值仅属于冻结候选基线，不授新代码资格" in lead
    assert "算法服务演进计划.md" in lead
    assert "<details>" in history and history.rstrip().endswith("</details>")
    assert "当前批次74：" in history and "最新GRAPH-03e1" in history
    assert "当前批次108：" in history
    guide = (ROOT / "design/模型架构设计能力对照.md").read_text(encoding="utf-8")
    evidence = guide.split("### 0.3 覆盖证据与保留工作", 1)[1].split("## 1. 当前结论", 1)[0]
    assert "当前候选按[195" not in evidence
    assert "历史195" in evidence and "不迁移" in evidence
    ledger = (ROOT / "组件开发台账.md").read_text(encoding="utf-8")
    pod_row = next(line for line in ledger.splitlines() if line.startswith("| `PODIdentification` |"))
    assert "硬中断、跨平台及真实业务未验" not in pod_row
    assert "受控硬退出" in pod_row and "历史通过不转移当前资格" in pod_row
    paths = [ROOT / "README.md", ROOT / "组件开发台账.md"] + [
        ROOT / "design" / (name + ".md") for name in
        ("项目当前状态与交付基线", "未完成开发与待确认清单", "算法服务演进计划")
    ]
    for path in paths:
        content = path.read_text(encoding="utf-8")
        assert "production_training_supported仍false" not in content
        assert "候选 API 未开放" not in content
        for target in re.findall(r"\]\(([^)]+)\)", content):
            if "://" in target or target.startswith("#"):
                continue
            assert (path.parent / target.split("#", 1)[0]).exists(), (path, target)
    for path in paths[2:]:
        archive = path.with_name(path.stem + "_历史至20260924.md")
        assert archive.is_file()
        assert archive.read_text(encoding="utf-8").startswith("> 历史快照")


def test_pod_recovery_handoff_matches_graph_capability_without_execution():
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.domain.recovery_capabilities import recovery_capabilities

    guide = (ROOT / "design/失败任务检查点预检接入说明.md").read_text(encoding="utf-8")
    section = guide.split("## POD重试不是统一的断点续训", 1)[1].split("POD03c5", 1)[0]
    rows = re.findall(r"^\| `(POD\w+)` \| `(\w+)` \| (.+) \|$", section, re.MULTILINE)
    assert len(rows) == 2 and {row[0] for row in rows} == {"PODProjection", "PODIdentification"}
    for component, stage_reuse, _ in rows:
        name = "pod-projection" if component == "PODProjection" else "pod-identification"
        recipe = json.loads((ROOT / f"contracts/examples/{name}-recipe.json").read_text(encoding="utf-8"))
        graph = ModelGraph.from_dict(recipe)
        report = recovery_capabilities(GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph)))
        assert report["stage_reuse"] == stage_reuse
        assert report["checkpoint_eligibility"] == "not_evaluated"
        assert len(report["nodes"]) == 1 and report["nodes"][0]["component"] == component
        assert report["nodes"][0]["internal_progress_status"] == "not_applicable"
        assert report["nodes"][0]["granularities"] == []
    for term in ("新Run重新执行CPU最小二乘", "不复用完成阶段", "possible_outcomes",
                 "对已进入调用的Run，未知/缺失停止证明拒绝",
                 "确未进入算法的Run必须由服务端同库事务关闭原许可",
                 "历史缺少原许可也不能补造", "canceled保持不可直接retry", "不传PID",
                 "single_process_only", "recorded_processes_only", "retry_authorized=false",
                 "调用已返回不代表进程已停止", "启动记录或绑定写入失败时不开算法门"):
        assert term in section
