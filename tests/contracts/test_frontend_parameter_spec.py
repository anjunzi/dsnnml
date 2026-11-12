"""Frontend documentation must not silently omit new catalog parameters."""

import json
from pathlib import Path

import pytest

from dsnnml.domain.component_registry import component_catalog
from dsnnml.service.acceptance import acceptance_metric_catalog

ROOT = Path(__file__).resolve().parents[2]


def test_lstm_fixed_physics_frontend_scope_matches_catalog():
    component = next(item for item in component_catalog() if item.component == "LSTMBlackbox")
    assert "单固定PINN" in component.parameter_descriptions["component_definition"]
    assert "预置/自定义LSTM附单固定PINN" in component.parameter_descriptions["checkpoint_interval_batches"]
    spec = json.loads((ROOT / "design/前端参数清单.json").read_text(encoding="utf-8"))
    rows = {row["parameter"]: row for item in spec["components"] if item["component"] == "LSTMBlackbox"
            for row in item["rows"]}
    assert "单固定PINN" in rows["component_definition"]["range"]
    assert "预置/自定义" in rows["checkpoint_interval_batches"]["display"]
    assert "规则和正权重" in rows["incremental"]["description_zh"]


def test_sac_step_candidate_schema_and_catalog_agree():
    from dsnnml.service.schemas import SACCandidateParameters

    schema = SACCandidateParameters.model_json_schema()
    field = schema["properties"]["checkpoint_interval_steps"]
    assert field["default"] is None
    assert {"type": "integer", "minimum": 0} in field["anyOf"]
    assert "checkpoint_interval_steps" not in schema["required"]
    component = next(item for item in component_catalog() if item.component == "SACAgent")
    assert component.parameter_types["checkpoint_interval_steps"] == "int"
    assert "回合尾" in component.parameter_descriptions["checkpoint_interval_steps"]
    guide = (ROOT / "design/SAC自定义组件接入指南.md").read_text(encoding="utf-8")
    assert "resumed_from_step" in guide and "省略/null沿父" in guide


def test_cnn_temporal_batch_configuration_matches_graph_schema():
    from dsnnml.domain.cnn_temporal_graph import graph_contract

    field = graph_contract()["nodes"]["LSTMBlackbox"]["parameters_schema"]["properties"]["checkpoint_interval_batches"]
    assert field["type"] == "integer" and field["minimum"] == field["default"] == 0
    assert "冻结CNN" in field["description_zh"]
    spec = json.loads((ROOT / "design/前端参数清单.json").read_text(encoding="utf-8"))
    component = next(item for item in spec["components"] if item["component"] == "LSTMBlackbox")
    row = next(item for item in component["rows"] if item["parameter"] == "checkpoint_interval_batches")
    assert "CNN→LSTM" in row["display"] and "CNN不更新" in row["description_zh"]
    document = (ROOT / "design/前端参数配置规范.md").read_text(encoding="utf-8")
    assert "resumed_from_epoch=0" in document and "resumed_from_batch>0" in document


def test_designed_field_physics_scope_is_explicit():
    spec = json.loads((ROOT / "design/前端参数清单.json").read_text(encoding="utf-8"))
    for name in ("GNNTopologyModel", "PODReducer"):
        section = next(item for item in spec["components"] if item["component"] == name)
        row = next(item for item in section["rows"] if item["parameter"] == "component_definition")
        assert "单固定单变量场PINN" in row["range"]
        assert "冻结" in row["range"]
    document = (ROOT / "design/前端参数配置规范.md").read_text(encoding="utf-8")
    assert "物理约束属于组合配置，不写入GNN内部架构定义" in document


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


def test_modal_and_transformer_search_documentation_keeps_runtime_boundaries():
    spec = json.loads((ROOT / "design/前端参数清单.json").read_text(encoding="utf-8"))
    rows = {item["component"]: {row["parameter"]: row for row in item["rows"]} for item in spec["components"]}
    assert "小于数据POD秩R" in rows["ModalTruncationCompensator"]["n_low"]["range"]
    assert "不是全场重建" in rows["ModalTruncationCompensator"]["n_low"]["description_zh"]
    hpo = rows["TransformerAnomalyDetector"]["hpo"]
    assert hpo["type"] == "anomaly_hpo"
    assert "window-anomaly-search-v1" in hpo["description_zh"]
    assert "不与incremental并用" in hpo["description_zh"]
    assert "hpo不得" not in rows["TransformerAnomalyDetector"]["component_definition"]["range"]
    document = (ROOT / "design/前端参数配置规范.md").read_text(encoding="utf-8")
    assert "modal_recovered_energy_fraction" in document and "可为负" in document
    count = sum(len(item.parameter_types) for item in component_catalog())
    assert f"1. {count} 个目录顶层参数可追溯" in document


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


def test_ewc_frontend_fields_match_runtime_request_schema():
    from dsnnml.service.training_parameters import training_parameter_catalog

    snapshot = json.loads((ROOT / "design/前端参数清单.json").read_text(encoding="utf-8"))["cnn_ewc_parameters"]
    schema = training_parameter_catalog().request_schemas["fine_tune"]
    fields = schema["$defs"]["CnnEwcRequest"]
    assert "cnn_ewc" in schema["properties"]
    assert set(snapshot["required_fields"]) == set(fields["required"]) == set(fields["properties"])
    rows = {row["path"].split(".")[-1]: row for row in snapshot["parameters"]}
    assert set(rows) == set(fields["properties"])
    for name, row in rows.items():
        assert all(row[key] for key in ("name_zh", "type", "range", "recommended_value", "description_zh"))
        assert fields["properties"][name]["description"]
    for name in ("sample_count", "batch_size"):
        field = fields["properties"][name]
        assert f'{field["minimum"]}..{field["maximum"]}' in rows[name]["range"]
    assert "request_schemas.fine_tune" in snapshot["source"]


@pytest.mark.parametrize("section,phrase", [("temporal_candidate_parameters", "同网格"),
                                           ("joint_candidate_parameters", "JointTemporalField")])
def test_temporal_candidate_interval_matches_request_schema(section, phrase):
    from dsnnml.service.training_parameters import training_parameter_catalog

    spec = json.loads((ROOT / "design/前端参数清单.json").read_text(encoding="utf-8"))
    row = spec[section]["parameters"][0]
    schema = training_parameter_catalog().request_schemas["fine_tune"]["properties"][row["path"]]
    integer = next(item for item in schema["anyOf"] if item["type"] == "integer")
    assert integer["minimum"] == 0 and schema["default"] is None
    assert phrase in schema["description"]
    assert all(row[key] for key in ("name_zh", "type", "range", "recommended_value", "description_zh"))
