"""Capability discovery never performs preflight or dispatch."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app


@pytest.mark.parametrize("single,seeded,roots", [
    (False, False, False), (False, False, True), (True, False, True),
    (False, True, True), (True, True, True),
])
def test_independent_read_only_discovery(tmp_path, monkeypatch, single, seeded, roots):
    def forbidden(*args, **kwargs):
        pytest.fail("capability query performed runtime/data/admission work")

    app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path] if roots else [],
                     tpe_submission_enabled=single, tpe_seeded_submission_enabled=seeded)
    for target in ("dsnnml.service.tpe_preflight_api.configuration_preflight",
                   "dsnnml.service.tpe_preflight_api.data_preflight",
                   "dsnnml.service.tpe_public_admission.submit"):
        monkeypatch.setattr(target, forbidden)
    with TestClient(app) as client:
        for _ in range(2):
            response = client.get("/capabilities/cnn-tpe-seeded")
            assert response.status_code == 200
            result = response.json()
            assert result["training_submission_enabled"] is seeded
            assert result["data_directories_configured"] is roots
            assert result["training_submission_supported"] is True
            assert result["failure_retry_supported"] is True
            assert result["failure_retry_enabled"] is False
            assert result["retry_scope"] == "closed_training_preparation_or_delivery_failure_lineage"
            for key in ("runtime_checked",
                        "automatic_restart_supported", "standalone_preflight_supported"):
                assert result[key] is False
            assert result["submission_endpoint"] == "/cnn/tpe/seeded/orders"
            schema = result["parameter_schema"]
            assert "repetitions" in schema["required"]
            assert all(p.get("description_zh") for p in schema["properties"].values())
        old = client.get("/capabilities/cnn-tpe").json()
        assert old["training_submission_enabled"] is single
        assert "repetitions" not in old["parameter_schema"]["properties"]
        spec = client.get("/openapi.json").json()
        # These are the same public discovery contracts on both platforms.
        # A configured flag is not an OS/runtime probe or execution permission.
        for schema_name in ("TPEPreflightCapabilities", "TPESeededCapabilities", "TPEMultiCapabilities"):
            fields = spec["components"]["schemas"][schema_name]["properties"]
            assert "Windows" in fields["training_submission_supported"]["description_zh"]
            assert "操作系统" in fields["training_submission_enabled"]["description_zh"]
            assert "操作系统" in fields["runtime_checked"]["description_zh"]
        props = spec["components"]["schemas"]["TPESeededCapabilities"]["properties"]
        assert all(p.get("description_zh") for p in props.values())
        assert "仅交付导入失败" in props["retry_scope"]["description_zh"]
        assert "不重新训练" in props["failure_retry_supported"]["description_zh"]
        scope = props["retry_scope"]["description_zh"]
        assert "预算耗尽" in scope and "422" in scope
        assert "提交不确定" in scope and "协调" in scope
        assert "已闭合明确导出/发布失败根Run" in scope
        assert "停止证明缺失" in scope
        assert "交付失败根Run及异常退出根Run不支持" not in scope
        retry = spec["paths"]["/cnn/tpe/seeded/jobs/{job_id}/retry"]["post"]
        assert "多代" in retry["summary"] and "首代" not in retry["summary"]
        assert not app.state.manager._orders.list_runs()
        assert not app.state.manager._futures
