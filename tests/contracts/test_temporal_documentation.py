"""Temporal handoff structure only: no data reads, parent qualification or training."""

import copy
import json
import re
from pathlib import Path

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.domain.recovery_capabilities import recovery_capabilities
from dsnnml.domain.temporal_graph import NETWORK_PARAMETERS
from dsnnml.domain.temporal_incremental import validate_frozen_temporal_recipe
from dsnnml.service.candidate_parent import candidate_recipe
from dsnnml.service.schemas import IncrementalCandidateSubmit

ROOT = Path(__file__).resolve().parents[2]


def test_temporal_design_shape_documented_counts_and_response_paths():
    from dsnnml.domain.graph_shapes import infer_graph_shapes
    from dsnnml.domain.temporal_design import plan_temporal_design
    from tests.service.test_temporal_design_plan import recipe

    guide = (ROOT / "design/POD-LSTM派生同网格组合接入指南.md").read_text(encoding="utf-8")
    section = guide.split("### 2.1 设计规划与逐层Shape", 1)[1].split("## 3.", 1)[0]
    for modes, count, shape_count, state in ((2, 618, 618, "exact"), (None, 655, None, "data_dependent")):
        raw = recipe(modes)
        plan = plan_temporal_design(raw, 40)
        shape = infer_graph_shapes(raw, {"batch": 2}, {"pod.snapshots.times": [40]})
        assert shape["valid"] and plan["network"]["parameter_count"] == count
        assert shape["parameter_count"] == shape_count and shape["shape_status"] == state
        assert shape["input_shapes"] == {"history": [2, 9]}
        assert shape["output_shapes"] == {"next_field": [2, 3]}
        assert shape["window_counts"] == {"train": 25, "validation": 3, "test": 3}
        expected_row = ("| n_modes=2 | 2 | false | 618 | 618 | exact |" if modes == 2 else
                        "| n_modes=null（自动选阶） | 3 | true | 655 | null | data_dependent |")
        assert expected_row in section
    for text in ("response.plan", "response.splits", "dispatch_authorized=false", "规划上界",
                 "待拟合", "不要把3自动填回n_modes", "error_items", "不能只检查HTTP 200"):
        assert text in section


def test_temporal_identity_documentation_separates_content_training_and_partitions():
    from dsnnml.training.temporal_candidate_identity import temporal_candidate_fingerprint
    from tests.training.test_temporal_candidate_identity import data

    guide = (ROOT / "design/同网格时序场候选接入说明.md").read_text(encoding="utf-8")
    section = guide.split("### 内容身份与代际来源：不要混成一个摘要", 1)[1]
    section = section.split("可选旧场景/新场景评估", 1)[0]
    names = re.findall(r"^\| ([a-z][a-z0-9_]*) \|", section, re.MULTILINE)
    source = data(stride=6)
    before = temporal_candidate_fingerprint(source)
    assert len(names) == len(set(names)) and set(names) == set(before)
    source.times[:] += 100
    after = temporal_candidate_fingerprint(source)
    assert before["sha256"] != after["sha256"]
    assert before["training_sha256"] == after["training_sha256"]
    assert before["split_sha256"] == after["split_sha256"]
    for text in ("不是请求参数", "ArtifactRef.checksum", "直接父", "不是全祖先数据去重",
                 "pod_source_identity", "normalization_source_identity", "pod_fit_samples",
                 "不能当作失败续训检查点", "保留已有目标文件"):
        assert text in section


def test_same_grid_frontend_parameter_table_matches_runtime_whitelist():
    guide = (ROOT / "design/前端参数配置规范.md").read_text(encoding="utf-8")
    section = guide.split("### 同网格 POD → LSTM → PODDecoder", 1)[1]
    section = section.split("LSTM 节点仅开放：", 1)[1].split("PODDecoder 不接收参数", 1)[0]
    names = re.findall(r"^\| ([a-z][a-z0-9_]*) \|", section, re.MULTILINE)
    assert len(names) == len(set(names))
    assert set(names) == NETWORK_PARAMETERS
    row = next(line for line in section.splitlines() if line.startswith("| checkpoint_interval_batches |"))
    assert "显式CPU" in row and "不是训练批量" in row


def test_same_grid_candidate_example_matches_schema_and_recipe_without_execution():
    guide = (ROOT / "design/同网格时序场候选接入说明.md").read_text(encoding="utf-8")
    section = guide.split("### 最小CPU候选请求示例", 1)[1].split("### 数据与指标", 1)[0]
    assert "不可原样提交" in section and "不表示已评估退化" in section
    raw = json.loads(section.split("```json", 1)[1].split("```", 1)[0])
    assert raw["artifact"]["checksum"] == "sha256:<NPZ_SHA256_64_HEX>"
    # A syntactically valid placeholder never proves actual bytes or provenance.
    raw["artifact"]["checksum"] = "sha256:" + "a" * 64
    value = IncrementalCandidateSubmit.model_validate(raw)
    ref = ArtifactRef.from_value(value.artifact)
    assert ref.metadata["contract_id"] == "same-grid-temporal-v1"
    assert value.device == "cpu" and value.temporal_checkpoint_interval_batches == 1
    assert value.assessment is None
    order = json.loads((ROOT / "sample_data/minimal_same_grid_temporal/production_order.local.json").read_text(encoding="utf-8"))
    before = copy.deepcopy(order)
    child = candidate_recipe(order, "example-parent", {
        "checkpoint_sha256": "a" * 64, "model_sha256": "b" * 64,
    }, value.model_dump())
    assert order == before
    graph = ModelGraph.from_dict(child)
    validate_frozen_temporal_recipe(ModelGraph.from_dict(order["recipe_snapshot"]), graph)
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    report = recovery_capabilities(profile)
    assert report["checkpoint_eligibility"] == "not_evaluated"
    network = next(node for node in report["nodes"] if node["component"] == "LSTMBlackbox")
    assert network["granularities"] == ["completed_batch"]
    parameters = next(node.parameters for node in graph.nodes if node.component == "LSTMBlackbox")
    assert parameters["checkpoint_interval_batches"] == value.temporal_checkpoint_interval_batches


def test_same_grid_assessment_example_matches_roles_and_frozen_recipe():
    from dsnnml.domain.temporal_incremental import resolved_temporal_candidate_parameters

    guide = (ROOT / "design/同网格时序场候选接入说明.md").read_text(encoding="utf-8")
    base = guide.split("### 最小CPU候选请求示例", 1)[1].split("### 数据与指标", 1)[0]
    raw = json.loads(base.split("```json", 1)[1].split("```", 1)[0])
    section = guide.split("### 给候选增加固定父子评估", 1)[1].split("## 恢复与交付边界", 1)[0]
    extra = json.loads(section.split("```json", 1)[1].split("```", 1)[0])
    assert set(extra) == {"assessment"}
    assert set(extra["assessment"]) == {"retention_data", "adaptation_data"}
    raw.update(extra)
    refs = [raw["artifact"], *raw["assessment"].values()]
    assert {ref["checksum"] for ref in refs} == {
        "sha256:<NPZ_SHA256_64_HEX>", "sha256:<RETENTION_NPZ_SHA256_64_HEX>",
        "sha256:<ADAPTATION_NPZ_SHA256_64_HEX>",
    }
    for index, ref in enumerate(refs):
        ref["checksum"] = "sha256:" + str(index + 1) * 64
    value = IncrementalCandidateSubmit.model_validate(raw)
    order = json.loads((ROOT / "sample_data/minimal_same_grid_temporal/production_order.local.json").read_text(encoding="utf-8"))
    before = copy.deepcopy(order)
    child = candidate_recipe(order, "example-parent", {
        "checkpoint_sha256": "a" * 64, "model_sha256": "b" * 64,
    }, value.model_dump())
    graph = ModelGraph.from_dict(child)
    validate_frozen_temporal_recipe(ModelGraph.from_dict(order["recipe_snapshot"]), graph)
    _, spec = resolved_temporal_candidate_parameters(graph)
    assert order == before and spec["assessment"] == raw["assessment"]
    for text in ("不可原样提交", "files_validated", "review_required", "summary.candidate_assessment",
                 "relative_rmse_increase", "null", "source_independence_verified",
                 "statistical_significance_assessed", "不重新拟合", "操作系统硬退出"):
        assert text in section


def test_same_grid_retry_example_does_not_mutate_training_configuration():
    from dsnnml.service.schemas import JobRetryRequest

    guide = (ROOT / "design/同网格时序场候选接入说明.md").read_text(encoding="utf-8")
    section = guide.split("### 完整批次恢复：接口接受不等于检查点合格", 1)[1]
    section = section.split("## 可复现模拟闭环", 1)[0]
    raw = json.loads(section.split("```json", 1)[1].split("```", 1)[0])
    assert set(raw) == {"idempotency_key", "reason"}
    value = JobRetryRequest.model_validate(raw)
    assert value.idempotency_key and value.reason
    for extra in ({"epochs": 3}, {"device": "cpu"}, {"artifact": {}}, {"checkpoint_path": "model.pt"},
                  {"overrides": {}}, {"overrides": None}):
        with pytest.raises(ValueError):
            JobRetryRequest.model_validate({**raw, **extra})
    for text in ("HTTP 202", "failed", "409", "resumed_from_epoch=0", "resumed_from_batch=1",
                 "resume_source_job_id", "Adam状态安装/更新之前", "不是加密签名验证", "OS硬退出",
                 "额外字段返回422", "不创建新Run"):
        assert text in section


def test_same_grid_pretraining_retry_handoff_distinguishes_absence_from_evidence():
    guide = (ROOT / "design/同网格时序场候选接入说明.md").read_text(encoding="utf-8")
    section = guide.split("### 训练尚未开始的失败，不等于丢失训练进度", 1)[1]
    section = section.split("### 保存间隔与尾批", 1)[0]
    for text in ("POST /jobs/{failed_id}/retry", "检查点不存在本身不是未训练证明",
                 "同图上游失败记录", "没有LSTM执行记录", "任何残留进度",
                 "202后failed", "resumed_from_epoch=0", "resumed_from_batch=0",
                 "resume_source_job_id为空", "任务谱系", "不变成随机初始化新训练"):
        assert text in section


def test_same_grid_sparse_progress_example_matches_window_count():
    import numpy as np

    from dsnnml.training.temporal_windows import plan_temporal_splits

    guide = (ROOT / "design/同网格时序场候选接入说明.md").read_text(encoding="utf-8")
    section = guide.split("### 保存间隔与尾批：前端显示的是哪一段进度", 1)[1]
    section = section.split("## 可复现模拟闭环", 1)[0]
    plan = plan_temporal_splits(np.arange(40, dtype=np.float64), sequence_length=3)["train"]
    assert plan.stop == 28 and len(plan) == 25
    rows = re.findall(r"^\| (?:第一轮|第二轮)[^|]+\| (\d+) \| (\d+) \| ([^|]+) \|$", section, re.MULTILINE)
    expected = []
    for epoch in range(2):
        for batch in range(1, (len(plan) + 6) // 7 + 1):
            cursor = min(batch * 7, len(plan))
            if batch % 3 == 0 or cursor == len(plan):
                expected.append((str(epoch), str(batch), str(cursor)))
        expected.append((str(epoch + 1), "0", "无部分轮进度"))
    assert rows == expected
    for text in ("非跨轮累计计数", "本次实际使用的恢复起点", "0表示仅完整epoch模式",
                 "不重复Adam更新", "不证明跨设备逐位一致"):
        assert text in section


def test_joint_frontend_parameters_and_current_recovery_handoff():
    from dsnnml.domain.joint_incremental import _profile, validate_frozen_joint_recipe
    from dsnnml.domain.joint_temporal import JOINT_PARAMETERS

    guide = (ROOT / "design/前端参数配置规范.md").read_text(encoding="utf-8")
    section = guide.split("### JointTemporalField ·", 1)[1].split("### SACAgent", 1)[0]
    names = re.findall(r"^\| `([a-z][a-z0-9_]*)` \|", section, re.MULTILINE)
    assert len(names) == len(set(names))
    assert set(names) == JOINT_PARAMETERS
    assert "joint_checkpoint_interval_batches" in section and "resumed_from_batch" in section
    assert "GPU/batch恢复和joint候选未开放" not in section
    handoff = (ROOT / "design/JointTemporalField重训与恢复接入规划.md").read_text(encoding="utf-8")
    current = handoff.split("## 6. Joint 父权重候选历史分批合同", 1)[0]
    for text in ("完整batch", "JOINT_CANDIDATE_RETRY_INVALID", "202", "409",
                 "not_fully_evaluated", "不重复更新两个网络", "共享Adam",
                 "JOINT_PARENT_AUTHORITY_INVALID", "JOINT_CANDIDATE_NOT_AVAILABLE",
                 "submission_status=conditional", "不搜索祖先", "非数值进度文件"):
        assert text in current
    retry_section = current.split("### 5.2 来源资格、文件预检与执行资格分开处理", 1)[1]
    from dsnnml.service.schemas import JobRetryRequest

    raw_retry = json.loads(retry_section.split("```json", 1)[1].split("```", 1)[0])
    assert set(raw_retry) == {"idempotency_key", "reason"}
    retry = JobRetryRequest.model_validate(raw_retry)
    assert retry.idempotency_key and retry.reason
    assert "POST /jobs/{failed_id}/retry/validate" in retry_section
    assert "GET /jobs/{job_id}" in retry_section
    order = json.loads((ROOT / "sample_data/minimal_joint_temporal/production_order.local.json").read_text(encoding="utf-8"))
    original = copy.deepcopy(order)
    # Schema and frozen-recipe mapping only; the placeholder is not real data.
    value = IncrementalCandidateSubmit(artifact={}, reason="documented batch mapping",
                                      device="cpu", joint_checkpoint_interval_batches=1)
    child = candidate_recipe(order, "example-parent", {
        "checkpoint_sha256": "a" * 64, "model_sha256": "b" * 64,
    }, value.model_dump())
    assert order == original
    _, budget, _ = validate_frozen_joint_recipe(order["recipe_snapshot"], child)
    assert budget["checkpoint_interval_batches"] == 1
    profile, _ = _profile(child, candidate=True)
    report = recovery_capabilities(profile)
    assert report["checkpoint_eligibility"] == "not_evaluated"
    assert report["nodes"][0]["granularities"] == ["completed_batch"]


def test_joint_explicit_restart_example_and_scope_match_schema():
    from pydantic import ValidationError

    from dsnnml.service.schemas import JobRestartRequest

    guide = (ROOT / "design/JointTemporalField重训与恢复接入规划.md").read_text(encoding="utf-8")
    section = guide.split("### 5.3 无进度失败：显式restart不是retry回退", 1)[1]
    section = section.split("## 6. Joint 父权重候选历史分批合同", 1)[0]
    raw = json.loads(section.split("```json", 1)[1].split("```", 1)[0])
    assert set(raw) == {"mode", "idempotency_key", "reason"}
    value = JobRestartRequest.model_validate(raw)
    assert value.mode == "from_parent" and value.reason.strip() and value.idempotency_key.strip()
    for change in ({"mode": "fresh"}, {"epochs": 2}, {"device": "cpu"},
                   {"reason": " "}, {"idempotency_key": " "}, {"runtime": {}}):
        with pytest.raises(ValidationError):
            JobRestartRequest.model_validate({**raw, **change})
    for text in ("POST /jobs/{failed_id}/restart/validate", "POST /jobs/{failed_id}/restart",
                 "JOINT_RESTART_PROGRESS_PRESENT", "JOB_RESTART_CONFLICT",
                 "JOINT_RESTART_REQUEST_FAILED", "不能自动确认", "不重新派发",
                 "不证明文件从未被人为删除", "服务主进程突然退出"):
        assert text in section


def test_joint_assessment_example_preserves_roles_and_frozen_recipe():
    from dsnnml.domain.joint_incremental import _profile, validate_frozen_joint_recipe

    guide = (ROOT / "design/JointTemporalField重训与恢复接入规划.md").read_text(encoding="utf-8")
    section = guide.split("### 5.6 候选加配对评估：完整请求模板", 1)[1]
    section = section.split("## 6. Joint 父权重候选历史分批合同", 1)[0]
    assert "不可原样提交" in section
    raw = json.loads(section.split("```json", 1)[1].split("```", 1)[0])
    for ref in (raw["artifact"], *raw["assessment"].values()):
        placeholder = ref["checksum"]
        assert placeholder in {"sha256:<NEW_NPZ_SHA256_64_HEX>",
                               "sha256:<RETENTION_NPZ_SHA256_64_HEX>"}
        ref["checksum"] = "sha256:" + ("b" if "RETENTION" in placeholder else "a") * 64
        assert ArtifactRef.from_value(ref).metadata["contract_id"] == "same-grid-temporal-v1"
    value = IncrementalCandidateSubmit.model_validate(raw)
    assert value.device == "cpu" and value.joint_checkpoint_interval_batches == 0
    assessment = value.assessment.model_dump()
    assert assessment == raw["assessment"]
    assert set(assessment) == {"retention_data", "adaptation_data"}
    assert value.artifact == assessment["adaptation_data"]
    order = json.loads((ROOT / "sample_data/minimal_joint_temporal/production_order.local.json").read_text(encoding="utf-8"))
    before = copy.deepcopy(order)
    child = candidate_recipe(order, "example-parent", {
        "checkpoint_sha256": "c" * 64, "model_sha256": "d" * 64,
    }, value.model_dump())
    validate_frozen_joint_recipe(order["recipe_snapshot"], child)
    _, spec = _profile(child, candidate=True)
    assert order == before and spec["assessment"] == assessment
    for text in ("files_validated", "review_required", "production_approved",
                 "source_independence_verified", "recursive_rollout_assessed=false",
                 "statistical_significance_assessed=false", "不重新执行Adam更新"):
        assert text in section


def test_joint_fresh_example_copies_configuration_and_removes_candidate_inheritance():
    from dsnnml.domain.training_capabilities import training_capabilities
    from dsnnml.service.retraining import build_retraining_request
    from dsnnml.service.schemas import RetrainRequest

    guide = (ROOT / "design/JointTemporalField重训与恢复接入规划.md").read_text(encoding="utf-8")
    section = guide.split("### 5.7 fresh配置重训与本新单失败续训", 1)[1]
    section = section.split("## 6. Joint 父权重候选历史分批合同", 1)[0]
    raw = json.loads(section.split("```json", 1)[1].split("```", 1)[0])
    body = RetrainRequest.model_validate(raw)
    assert set(raw) == {"idempotency_key"} and body.idempotency_key
    order = json.loads((ROOT / "sample_data/minimal_joint_temporal/production_order.local.json").read_text(encoding="utf-8"))
    order["order_id"] = "example-ordinary-order"
    before = copy.deepcopy(order)
    source = {"job_id": "example-config-source", "device": "cpu"}
    request, provenance = build_retraining_request(source, order, body)
    assert order == before and request.initialization_policy == "fresh"
    assert request.recipe_snapshot == order["recipe_snapshot"]
    assert request.data_bindings == order["data_bindings"]
    assert provenance["kind"] == "configuration_only" and provenance["job_id"] == source["job_id"]
    graph = ModelGraph.from_dict(request.recipe_snapshot)
    GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    candidate = copy.deepcopy(order)
    candidate["recipe_snapshot"] = candidate_recipe(order, "example-parent", {
        "checkpoint_sha256": "a" * 64, "model_sha256": "b" * 64,
    }, IncrementalCandidateSubmit(artifact={}, reason="candidate gap", device="cpu").model_dump())
    candidate_before = copy.deepcopy(candidate)
    copied, provenance = build_retraining_request(source, candidate, body)
    assert "incremental" not in copied.recipe_snapshot["nodes"][0]["parameters"]
    assert provenance["removed_parent_settings"] == [copied.recipe_snapshot["nodes"][0]["node_id"] + ".incremental"]
    graph = ModelGraph.from_dict(copied.recipe_snapshot)
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    capability = next(mode for mode in training_capabilities(profile)["modes"] if mode["operation"] == "retrain")
    assert capability["status"] == "conditional"
    assert "JointTemporalField" in " ".join(capability["requirements_zh"])
    assert "JointTemporalField" in RetrainRequest.model_json_schema()["properties"]["recipe_snapshot"]["description"]
    assert candidate == candidate_before
    for text in ("configuration_source", "resume_source_job_id", "不重拟合POD",
                 "自动移除整个incremental", "显式提交完整recipe_snapshot", "removed_parent_settings"):
        assert text in section
