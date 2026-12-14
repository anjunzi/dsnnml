"""Documentation contracts: no training, downloads, deployment or production DB access."""
from __future__ import annotations

import ast
import json
import re

import pytest

from examples.api_integration.prepare_requests import ROOT, build_requests
from scripts.audit_documentation import INDEX, audit, documents
from scripts.audit_documentation import render as render_inventory
from scripts.build_api_documentation import METHODS, OUTPUT, render, snapshot


def test_http_handoff_does_not_reintroduce_completed_shape_todos():
    guide = (ROOT / "examples/api_integration/README.md").read_text(encoding="utf-8")
    for stale in ("统一预检Shape集成仍待", "冻结CNN组合及预检Shape集成仍待",
                  "冻结CNN组合与生产预检Shape集成仍待", "投影/辨识专项观察仍未完成"):
        assert stale not in guide


def test_current_capability_summary_does_not_regress_semantics_or_onnx_scope():
    guide = (ROOT / "design/项目当前状态与交付基线.md").read_text(encoding="utf-8")
    current = guide.split("## 2. 当前能力矩阵", 1)[1].split("## 历史阶段快讯", 1)[0]
    for stale in ("Linux所属树未验", "语义仅核对特征数组", "归一化包装/GPU导入未开放"):
        assert stale not in current
    for supported in ("完整模型/优化器载荷", "固定归一化", "显式展平"):
        assert supported in current


@pytest.fixture(scope="module")
def current_api():
    return snapshot()


def test_api_snapshot_and_reference_match_current_registered_app(current_api):
    spec, sources = current_api
    assert json.loads((OUTPUT / "openapi.json").read_text(encoding="utf-8")) == spec
    assert (OUTPUT / "HTTP_API_REFERENCE.md").read_text(encoding="utf-8") == render(spec, sources)
    assert {path for path in spec["paths"] if path.startswith("/cnn/tpe/multi/")} == {
        "/cnn/tpe/multi/orders", "/cnn/tpe/multi/jobs/{job_id}/retry"}
    assert "/capabilities/cnn-tpe-multi" in spec["paths"]


def test_tpe_orders_explain_local_data_and_forbid_publication(current_api):
    schemas = current_api[0]["components"]["schemas"]
    for name in ("TPEOrderSubmit", "SeededTPEOrderSubmit", "MultiTPEOrderSubmit"):
        fields = schemas[name]["properties"]
        assert fields["publication_required"]["const"] is False
        assert "data_bindings" in schemas[name]["required"]
        assert fields["data_bindings"]["minProperties"] == fields["data_bindings"]["maxProperties"] == 1
        assert not {"training_control", "initialization_source"} & set(fields)
        assert fields["delivery_options"]["maxProperties"] == 0
        binding = fields["data_bindings"]["description"]
        assert "grid-supervised-v1" in binding and "本地" in binding
        assert "publication_required=true" not in binding
    assert "const" not in schemas["ProductionOrderSubmit"]["properties"]["publication_required"]


def test_zero_parameter_counts_remain_integer_not_boolean(current_api):
    spec, _ = current_api
    schemas = spec["components"]["schemas"]
    for name in ("GraphShapeAdapter", "BlackboxConstraintCalculation",
                 "GraphConstraintCalculation", "GraphShapeConstraint"):
        field = schemas[name]["properties"]["parameter_count"]
        assert field["type"] == "integer"
        assert type(field["const"]) is int and field["const"] == 0
    flag = schemas["GraphConstraintCalculation"]["properties"]["operators_verified"]
    assert flag["type"] == "boolean" and flag["const"] is False


def test_publication_objects_document_optional_inference_metadata_and_partial_receipts(current_api):
    spec, _ = current_api
    schema = spec["components"]["schemas"]["S3PublicationStatus"]
    description = schema["properties"]["objects"]["description"]
    for role in ("model", "model_card", "manifest", "inference_metadata"):
        assert role in description
    for boundary in ("基础", "场", "时序", "部分回执", "不表示整体发布成功"):
        assert boundary in description


def test_each_operation_has_request_template_and_source(current_api):
    spec, sources = current_api
    guide = (OUTPUT / "HTTP_API_REFERENCE.md").read_text(encoding="utf-8")
    for path, item in spec["paths"].items():
        for method in item:
            if method not in METHODS:
                continue
            section = guide.split(f"### `{method.upper()} {path}`", 1)[1].split("\n### ", 1)[0]
            assert "curl -i -X " + method.upper() in section
            assert "HTTP 状态" in section
            assert (ROOT / sources[path, method]).is_file()


def test_temporal_semantic_contract_keeps_read_only_scope_and_failure_guidance(current_api):
    spec, _ = current_api
    operation = spec["paths"]["/jobs/{job_id}/cnn-temporal-semantics/validate"]["post"]
    assert "requestBody" not in operation
    assert "404" in operation["responses"]
    schema = spec["components"]["schemas"]["CnnTemporalSemanticsValidationResult"]
    fields = schema["properties"]
    assert set(fields["status"]["enum"]) == {"not_checked", "semantics_verified", "invalid", "incomplete"}
    assert fields["check_scope"]["const"] == "feature_source_model_and_optimizer"
    assert fields["schema_version"]["const"] == "1.1"
    assert "model_identity" in fields
    for key in ("cleanup_allowed", "references_checked", "training_performed", "feature_values_recomputed"):
        assert fields[key]["const"] is False
    assert all(field.get("description") for field in fields.values())
    assert "pending_checks" in schema["required"]
    guide = (ROOT / "design/CNN-LSTM制品保留与安全清理规范.md").read_text(encoding="utf-8")
    for text in ("SEMANTICS_BUSY", "SEMANTICS_TIMEOUT", "SEMANTICS_FAILED", "SEMANTICS_INVALID",
                 "SEMANTICS_CHANGED", "FILES_NOT_VERIFIED", "RUN_NOT_SUCCEEDED", "UNSUPPORTED_RECIPE",
                 "feature_source_model_and_optimizer", "model_and_optimizer_payload", "不保证45秒",
                 'curl -i -X POST "${BASE_URL}/jobs/REPLACE_JOB_ID/cnn-temporal-semantics/validate"'):
        assert text in guide


def test_inventory_local_links_and_json():
    paths = documents()
    assert audit(paths) == []
    assert INDEX.read_text(encoding="utf-8") == render_inventory(paths)


def test_inventory_order_is_platform_independent():
    names = [path.relative_to(ROOT).as_posix() for path in documents()]
    assert names == sorted(names)


def test_general_dataset_guide_covers_exact_current_catalog():
    catalog = json.loads((ROOT / "contracts/dataset-contracts.json").read_text(encoding="utf-8"))
    guide = (ROOT / "design/数据集与数据库对接规范.md").read_text(encoding="utf-8")
    current_catalog = guide.split("## 2. 当前支持范围", 1)[1].split("## 3.", 1)[0]
    rows = re.findall(r"^\| `([\w-]+-v\d+)` \|", current_catalog, re.M)
    assert len(rows) == len(set(rows))
    assert set(rows) == {item["contract_id"] for item in catalog["contracts"]}


def test_example_request_wrappers_match_models_and_graph():
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.coupling_schemas import RedistributionRequest
    from dsnnml.service.schemas import (
        ComponentDefinitionValidationRequest,
        DatasetValidationRequest,
        JobCancelRequest,
        JobRetryRequest,
        ModelGraphValidationRequest,
        ProductionOrderSubmit,
        RetrainRequest,
    )
    requests = build_requests()
    for name, model in {
        "component-definition-validation.json": ComponentDefinitionValidationRequest,
        "production-order.json": ProductionOrderSubmit, "graph-validation.json": ModelGraphValidationRequest,
        "dataset-validation.json": DatasetValidationRequest, "retry.json": JobRetryRequest,
        "cancel.json": JobCancelRequest, "retrain.json": RetrainRequest,
        "coupling-redistribute.json": RedistributionRequest,
    }.items():
        model.model_validate(requests[name])
    graph = ModelGraph.from_dict(requests["graph-validation.json"]["graph"])
    assert GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph)).shape.value
    assert requests["production-order.json"]["device"] == "cpu"
    assert requests["production-order.json"]["acceptance_criteria"] == []


def test_example_preflights_and_error_contract_without_training(tmp_path):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app

    def forbidden(*args, **kwargs):
        raise AssertionError("documentation examples must not train")

    requests = build_requests()
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        for path in ("/capabilities/components", "/capabilities/devices", "/capabilities/training-parameters"):
            assert client.get(path).status_code == 200
        for path, name in (("/model-graphs/validate", "graph-validation.json"),
                           ("/component-definitions/validate", "component-definition-validation.json"),
                           ("/datasets/validate", "dataset-validation.json")):
            result = client.post(path, json=requests[name])
            assert result.status_code == 200, result.text
            assert result.json()["valid"] is True, result.text
        coupled = client.post("/coupling/redistribute", json=requests["coupling-redistribute.json"])
        assert coupled.status_code == 200, coupled.text
        assert coupled.json()["actual_total"] == pytest.approx(3.0)
        invalid = client.post("/production-orders", json={})
        assert invalid.status_code == 422
        assert invalid.json()["error"]["code"] == "REQUEST_VALIDATION_FAILED"
        assert client.get("/jobs").json()["jobs"] == []


def test_documentation_utilities_keep_python38_syntax():
    for path in (ROOT / "scripts/build_api_documentation.py", ROOT / "scripts/audit_documentation.py",
                 ROOT / "examples/api_integration/prepare_requests.py"):
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 8))


def test_pod_metric_handoff_example_matches_numeric_null_semantics():
    import numpy as np

    from dsnnml.models.reduction.trajectory_metrics import coordinate_errors

    guide = (ROOT / "design/API接入总规范.md").read_text(encoding="utf-8")
    section = guide.split("### POD评估指标展示与验收解释", 1)[1].split("### 4.3 ", 1)[0]
    example = json.loads(re.findall(r"```json\s*(.*?)```", section, re.S)[0])
    assert example == coordinate_errors(np.array([[0., 2.], [0., 2.]]), np.zeros((2, 2)))
    for term in ("report.fit", "report.evaluation[].metrics", "不混合不同单位求总RMSE",
                 "initial_projection_residual", "maximum_over_evaluation_trajectories",
                 "字段缺失不能补0", "supplied_trajectory_only", "不能用训练残差替代验收误差"):
        assert term in section


def test_pod_registration_handoff_matches_routes_and_sync_contract(current_api):
    spec, _ = current_api
    guide = (ROOT / "design/API接入总规范.md").read_text(encoding="utf-8")
    section = guide.split("### POD独立制品登记与下载", 1)[1].split("### 4.3 ", 1)[0]
    schemas = spec["components"]["schemas"]
    for base, request, response, fields in (
        ("/pod-projections", "ProjectionBuildRequest", "ProjectionRegistration",
         {"source", "basis", "sample_period_seconds"}),
        ("/pod-identifications", "IdentificationRequest", "IdentificationRegistration",
         {"basis", "training", "evaluation", "sample_period_seconds"}),
    ):
        operation = spec["paths"][base]["post"]
        assert operation["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith("/" + request)
        assert operation["responses"]["201"]["content"]["application/json"]["schema"]["$ref"].endswith("/" + response)
        assert set(schemas[request]["properties"]) == fields
        assert schemas[request]["additionalProperties"] is False
        assert "非幂等" in operation["description"]
        row = next(line for line in section.splitlines() if line.startswith("| `POST " + base + "`"))
        assert set(re.findall(r"`(\w+)`", row.split("|")[2])) == fields
        for suffix in ("/{artifact_id}", "/{artifact_id}/model"):
            assert "get" in spec["paths"][base + suffix]
            assert "GET " + base + suffix in section
    for term in ("响应未知时不能盲目重试", "不创建订单/Run", "idempotency_key",
                 "artifact.checksum", "POD_REGISTRATION_NOT_FOUND", "POD_IDENTIFICATION_NOT_FOUND",
                 "POD_REGISTRATION_INVALID", "POD_IDENTIFICATION_REGISTRATION_INVALID",
                 "读取已登记辨识包不重新拟合", "不代表机器断电持久性", "HTTP201等同于业务发布批准"):
        assert term in section


def test_pod_guide_distinguishes_file_input_and_numerical_qualification(current_api):
    spec, _ = current_api
    schemas = spec["components"]["schemas"]
    assert "pod_inputs" in schemas["ProductionOrderPreflightCheck"]["properties"]["name"]["enum"]
    observation = schemas["ProductionPODObservation"]["properties"]
    for name in ("cross_file_consistency_verified", "cross_file_checks", "budget_evidence"):
        assert name in observation and observation[name]["description"]
    guide = (ROOT / "design/API接入总规范.md").read_text(encoding="utf-8")
    section = guide.split("### 4.2.2 ", 1)[1].split("### 4.2.3 ", 1)[0]
    for term in ("pod_inputs", "POD_ORDER_INPUTS_INVALID", "POD_ORDER_INPUTS_UNVERIFIED",
                 "cross_file_consistency_verified", "budget_evidence", '"submission_ready": false',
                 "不构建包比对", "不排队、不自动重试"):
        assert term in section
    operation = spec["paths"]["/pod-identifications/validate"]["post"]
    assert operation["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith("/IdentificationRequest")
    numeric = guide.split("### 4.2.4 ", 1)[1].split("### 4.3 ", 1)[0]
    for term in ("training_design_only", "full_execution_verified=false", "POD_IDENTIFICATION_INSPECTION_BUSY",
                 "POD_IDENTIFICATION_INSPECTION_TIMEOUT", "不保证HTTP端到端30秒", "不因此自动改变"):
        assert term in numeric
    assert "pod_numerics" in schemas["ProductionOrderPreflightCheck"]["properties"]["name"]["enum"]
    assert "pod_submission" in schemas["ProductionOrderPreflightCheck"]["properties"]["name"]["enum"]
    assert "pod_submission" in schemas["ProductionOrderPreflightCheck"]["properties"]["details"]["description"]
    for term in ("submission_prerequisites_only", "verified_bindings", "unresolved_bindings",
                 "execution_checks_pending", "single_file_unverified_count", "specialized_verified_count",
                 '"submission_ready": true', "reusable_authorization", "202受理"):
        assert term in section
    assert "pod_numerical_validation" in schemas["ProductionOrderPreflightResult"]["properties"]
    for term in ("pod_numerical_validation", "POD_NUMERICAL_EVIDENCE_MISMATCH", "not_applicable", "pod_numerics"):
        assert term in section
    envelope = schemas["ProductionPODNumericalReport"]["properties"]
    assert set(envelope["component"]["enum"]) == {"PODIdentification", "PODProjection"}
    assert envelope["projection_artifact_identity_verified"]["description"]
    for term in ("POD_PROJECTION_INSPECTION_INVALID", "POD_PROJECTION_INSPECTION_BUSY",
                 "projection_artifact_identity_verified", "pod-projection-identity-inspection-v1"):
        assert term in section
    operation = spec["paths"]["/pod-projections/validate"]["post"]
    assert operation["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith("/ProjectionInspectionRequest")
    projection = guide.split("### POD投影实际包身份检查", 1)[1].split("### 4.3 ", 1)[0]
    for term in ("projection_identity_validation", "projection_artifact_identity_verified=true",
                 "rollout_performed=false", "full_execution_verified=false", "POD_PROJECTION_INSPECTION_BUSY",
                 "POD_PROJECTION_INSPECTION_TIMEOUT", "不接受客户端", "独立接口返回不能单独授予资格"):
        assert term in projection


def test_pod_handoff_separates_basis_learning_inspection_and_cli_execution(current_api):
    import inspect

    from dsnnml.models.reduction import PODReducer
    from dsnnml.service.pod_identification_inspection import IdentificationInspectionReport
    from dsnnml.service.pod_projection_inspection import ProjectionInspectionReport

    guide = (ROOT / "design/API接入总规范.md").read_text(encoding="utf-8")
    section = guide.split("### POD三种计算与样例选择", 1)[1].split("### POD评估指标", 1)[0]
    assert inspect.signature(PODReducer.fit).parameters["energy_threshold"].default == .99
    assert inspect.signature(PODReducer.fit).parameters["n_modes"].default is None
    spec, _ = current_api
    for kind, model in (("projections", ProjectionInspectionReport),
                        ("identifications", IdentificationInspectionReport)):
        assert "post" in spec["paths"]["/pod-" + kind + "/validate"]
        fields = model.model_json_schema()["properties"]
        assert fields["training_performed"]["const"] is False
        assert fields["full_execution_verified"]["const"] is False
    for name in ("projection", "identification"):
        module = "scripts.run_pod_" + name + "_example"
        assert "python -m " + module + " --output-dir " in section
        # Parse only: CLI examples create new Runs and must not run in a doc check.
        tree = ast.parse((ROOT / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8"))
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        assert any(isinstance(node.func, ast.Attribute) and node.func.attr == "mkdir"
                   and any(arg.arg == "exist_ok" and isinstance(arg.value, ast.Constant)
                           and arg.value.value is False for arg in node.keywords) for node in calls)
    for term in ("n_modes", "energy_threshold", "默认0.99", "forward输出重构全场",
                 "不是新增HTTP路径", "正式拟合仍检查", "验收轨迹不进入训练设计矩阵",
                 "每个输出目录必须不存在", "先同步登记制品", "不代表辨识HTTP接口",
                 "不表示投影/辨识接口支持ONNX交付", "full_execution_verified=false"):
        assert term in section


def test_rbf_handoff_keeps_auto_selection_distinct_from_acceptance_and_release(current_api):
    guide = (ROOT / "design/API接入总规范.md").read_text(encoding="utf-8")
    section = guide.split("### RBF自动选参与误差展示", 1)[1].split("### 4.3 ", 1)[0]
    params = json.loads(re.findall(r"```json\s*(.*?)```", section, re.S)[0])
    assert params == {"c": None, "ridge": .000001, "field_variables": []}
    spec, _ = current_api
    assert "post" in spec["paths"]["/production-orders"]
    assert "get" in spec["paths"]["/jobs/{job_id}/card"]
    for term in ("lifter.interpolation_data", "extra.fit_report.c", "summary.loocv_error",
                 "null", "未计算", "不是独立验证误差", "acceptance_status",
                 "FieldSurrogate", "不自动重训旧Run", "原冻结157候选仍含此缺陷"):
        assert term in section


def test_api_guide_keeps_superseded_progress_out_of_current_instructions(current_api):
    guide = (ROOT / "design/API接入总规范.md").read_text(encoding="utf-8")
    current, history = guide.split("## 附录：Shape 接入历史记录（非当前状态）", 1)
    spec, _ = current_api
    operations = sum(method in METHODS for item in spec["paths"].values() for method in item)
    schemas = len(spec["components"]["schemas"])
    assert f"API当前{operations}操作/{schemas}Schema" in current
    for stale in ("最新GRAPH-03e2", "公开专项验收中", "统一预检Shape集成仍待",
                  "整体Shape覆盖收敛仍待", "投影/辨识专项观察仍待"):
        assert stale not in current
    assert "API128操作/237Schema" in history
    assert "统一预检Shape集成仍待" in history
    assert "仍独立默认关闭" in current
    scope = json.loads((ROOT / "design/当前版本验收范围.json").read_text(encoding="utf-8"))
    assert f"当前候选标识：`{scope['current_candidate']['id']}`" in current
    assert "当前版本验收范围.json" in current
    for stale in ("当前冻结候选为229", "当前新包已完成源码/wheel/两平台安装副本646",
                  "双平台固定组合影响面各838通过"):
        assert stale not in current
        assert stale in history  # Retain the original evidence, not current qualification.
    assert "普通CNN显式失败retry" in current and "缺失、损坏或身份不符" in current
    assert "不重新训练历史Run" in current


def test_architecture_guide_explains_current_pod_submission_without_claiming_execution(current_api):
    spec, _ = current_api
    checks = spec["components"]["schemas"]["ProductionOrderPreflightCheck"]["properties"]["name"]["enum"]
    assert {"pod_inputs", "pod_numerics", "pod_submission"} <= set(checks)
    guide = (ROOT / "design/模型架构设计能力对照.md").read_text(encoding="utf-8")
    for stale in ("专用合同的通用准入覆盖仍缺", "专用合同统一数据准入覆盖继续作为明确后续差距保留",
                  "再将同一内核接入统一生产预检"):
        assert stale not in guide
    current = guide.split("### 统一生产预检复用Shape内核", 1)[1].split("### 分支评审", 1)[0]
    for term in ("pod_inputs", "pod_numerics", "pod_submission", "specialized_verified_count",
                 "submission_ready=true", "full_execution_verified=false", "reusable_authorization=false",
                 "不接受客户端", "本次", "忙/超时"):
        assert term in current


def test_modal_handoff_distinguishes_async_retry_fresh_training_and_release(current_api):
    from dsnnml.service.schemas import JobRetryRequest, RetrainRequest

    guide = (ROOT / "design/模态截断补偿接入说明.md").read_text(encoding="utf-8")
    section = guide.split("## 公开恢复与重新训练调用", 1)[1].split("## 数据制品", 1)[0]
    spec, _ = current_api
    for path, method in (("/jobs/{job_id}/retry", "post"), ("/jobs/{job_id}/retrain", "post"),
                         ("/jobs/{job_id}/checkpoint-validation", "get"),
                         ("/jobs/{job_id}/modal-cleanup/preview", "post")):
        assert method in spec["paths"][path]
        assert path in section
    retry, fresh = [json.loads(raw) for raw in re.findall(r"```json\s*(.*?)```", section, re.S)]
    assert set(retry) == {"idempotency_key", "reason"}
    assert JobRetryRequest.model_validate(retry).idempotency_key
    assert set(fresh) == {"idempotency_key", "initialization_policy"}
    assert RetrainRequest.model_validate(fresh).initialization_policy == "fresh"
    for term in ("202只表示受理", "新Run", "仍可能先返回202", "不会回退从零训练",
                 "完整epoch", "不再更新权重", "canceled", "409", "acceptance_status",
                 "不等于发布批准", "跨Windows/Linux搬迁恢复未验证"):
        assert term in section


def test_gnn_recovery_handoff_separates_file_preview_retry_and_fresh(current_api):
    from dsnnml.service.schemas import JobRetryRequest, RetrainRequest

    guide = (ROOT / "design/GNN候选模型开发分解.md").read_text(encoding="utf-8")
    section = guide.split("### 普通CPU恢复与只读检查边界", 1)[1].split("## 4.", 1)[0]
    spec, _ = current_api
    for path, method in (("/jobs/{job_id}/checkpoint-validation", "get"),
                         ("/jobs/{job_id}/retry", "post"),
                         ("/jobs/{job_id}/retrain", "post")):
        assert path in section and method in spec["paths"][path]
    retry, fresh = [json.loads(raw) for raw in re.findall(r"```json\s*(.*?)```", section, re.S)]
    assert set(retry) == {"idempotency_key", "reason"}
    assert JobRetryRequest.model_validate(retry).reason
    assert set(fresh) == {"idempotency_key", "initialization_policy"}
    assert RetrainRequest.model_validate(fresh).initialization_policy == "fresh"
    for term in ("files_verified", "not_fully_evaluated", "checkpoint_payload",
                 "actual_recovery", "stage_identity_unavailable", "202只表示受理",
                 "上游失败", "缺少检查点不构成从零许可", "gnn_epoch_start",
                 "每epoch一次更新", "1e-9", "不跨Windows/Linux搬迁", "不加载Torch"):
        assert term in section


def test_field_recovery_handoff_separates_acceptance_from_actual_resume(current_api):
    from dsnnml.service.schemas import JobRetryRequest

    guide = (ROOT / "design/FieldSurrogate候选模型开发分解.md").read_text(encoding="utf-8")
    section = guide.split("## 普通固定组合恢复边界", 1)[1].split("更新：2026-09-23", 1)[0]
    spec, _ = current_api
    for path, method in (("/jobs/{job_id}/retry", "post"), ("/jobs/{job_id}", "get"),
                         ("/jobs/{job_id}/checkpoint-validation", "get"),
                         ("/jobs/{job_id}/card", "get"), ("/jobs/{job_id}/model", "get")):
        assert path in section and method in spec["paths"][path]
    request, = [json.loads(raw) for raw in re.findall(r"```json\s*(.*?)```", section, re.S)]
    assert set(request) == {"idempotency_key", "reason"}
    assert JobRetryRequest.model_validate(request).idempotency_key
    for term in ("assembly_sha256", "不是数字签名", "不会回退从零训练", "不补造旧凭据",
                 "不是零拟合的仅交付恢复", "202只表示受理", "files_verified", "409",
                 "跨Windows/Linux搬迁续训未验证", "不借用全局索引", "数据方"):
        assert term in section


def test_modal_shape_handoff_table_matches_public_response_without_jobs(tmp_path):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app

    guide = (ROOT / "design/模态截断补偿接入说明.md").read_text(encoding="utf-8")
    section = guide.split("## 结构Shape与逐层对应", 1)[1].split("## 公开恢复与重新训练调用", 1)[0]
    request = json.loads(re.findall(r"```json\s*(.*?)```", section, re.S)[0])
    rows = re.findall(r"^\| `(net\.\d+)` \| `(\w+)` \| `(\[[^]]+\])` \| `(\[[^]]+\])` \| (\d+) \|$", section, re.M)
    assert len(rows) == 5

    def forbidden(*args, **kwargs):
        raise AssertionError("shape documentation must not execute a job")

    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        response = client.post("/model-architectures/infer-shapes", json=request)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["valid"] and report["shape_status"] == "exact"
        assert report["parameter_count"] == 38 and not report["dispatch_authorized"]
        actual = [(row["module_path"], row["operation"], row["input_shape"], row["output_shape"],
                   row["parameter_count"]) for row in report["layers"]]
        assert actual == [(name, op, json.loads(left), json.loads(right), int(count))
                          for name, op, left, right, count in rows]
        del request["task_dimensions"]["pod_modes"]
        unknown = client.post("/model-architectures/infer-shapes", json=request).json()
        assert unknown["valid"] and unknown["shape_status"] == "data_dependent"
        assert unknown["parameter_count"] is None
        assert unknown["output_shapes"]["high_coefficients"] == [2, "Q"]
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []
    for term in ("n_high", "Q=R−n_low", "null不是0", "不代表序列训练", "训练包装器",
                 "不开放自定义架构", "dispatch_authorized=false"):
        assert term in section
