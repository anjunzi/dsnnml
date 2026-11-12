import re

from fastapi.testclient import TestClient

from dsnnml.domain.component_registry import _json_schema_for, component_catalog
from dsnnml.domain.parameter_localization import PARAMETER_DESCRIPTIONS_ZH
from dsnnml.service.app import create_app


def without_chinese_annotations(value):
    if isinstance(value, dict):
        return {key: without_chinese_annotations(item) for key, item in value.items() if key != "description_zh"}
    if isinstance(value, list):
        return [without_chinese_annotations(item) for item in value]
    return value


def assert_localized(schema):
    assert re.search(r"[\u4e00-\u9fff]", schema["description_zh"])
    assert "describe" not in schema
    for child in schema.get("properties", {}).values():
        assert_localized(child)
    if "items" in schema:
        assert_localized(schema["items"])


def test_all_declared_parameters_have_explicit_chinese_descriptions_and_unchanged_constraints():
    for component in component_catalog():
        result = component.to_dict()
        assert "parameters" not in result
        assert result["default_parameters"] == component.default_parameters
        for name, type_name in component.parameter_types.items():
            assert name in component.parameter_descriptions or name in PARAMETER_DESCRIPTIONS_ZH
            schema = result["parameter_schema"]["properties"][name]
            assert_localized(schema)
            expected = _json_schema_for(type_name)
            if name in component.parameter_descriptions:
                expected["description"] = component.parameter_descriptions[name]
            if name in component.default_parameters:
                expected["default"] = component.default_parameters[name]
            if component.component == "CNNFieldEncoder" and name in ("grid_length", "grid_depth", "grid_height", "grid_width"):
                expected["minimum"] = 2
            if component.component == "ModalTruncationCompensator":
                expected.update({
                    "n_low": {"minimum": 1, "maximum": 511},
                    "hidden": {"minimum": 1, "maximum": 1024},
                    "epochs": {"minimum": 1}, "batch_size": {"minimum": 1},
                    "early_stopping_patience": {"minimum": 1},
                    "seed": {"minimum": 0, "maximum": 2**32 - 1},
                    "lr_scheduler": {"enum": ["none", "cosine"]},
                    "lr": {"exclusiveMinimum": 0}, "grad_clip": {"exclusiveMinimum": 0},
                    "early_stopping_min_delta": {"minimum": 0},
                }[name])
            # Some source contracts already carry Chinese annotations. Compare
            # constraints on both sides, not the annotation insertion history.
            assert without_chinese_annotations(schema) == without_chinese_annotations(expected)


def test_localized_catalog_does_not_mutate_shared_schemas_or_defaults():
    cnn = next(c for c in component_catalog() if c.component == "CNNFieldEncoder")
    properties = cnn.to_dict()["parameter_schema"]["properties"]
    properties["channels"]["items"]["description_zh"] = "changed"
    properties["channels"]["default"].append(999)
    properties["hpo"]["properties"]["seed"]["description_zh"] = "changed"
    fresh = cnn.to_dict()["parameter_schema"]["properties"]
    assert fresh["channels"]["items"]["description_zh"] != "changed"
    assert 999 not in fresh["channels"]["default"]
    assert fresh["hpo"]["properties"]["seed"]["description_zh"] != "changed"


def test_http_response_preserves_nested_chinese_annotations(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.get("/capabilities/components")
        assert response.status_code == 200
        payload = response.json()
        assert payload["schema_version"] == "2.0"
        openapi = client.get("/openapi.json").json()
        properties = openapi["components"]["schemas"]["ComponentCapabilityItem"]["properties"]
        assert "parameters" not in properties
        assert "parameter_schema" in properties
        for component in payload["components"]:
            assert "parameters" not in component
            for schema in component["parameter_schema"]["properties"].values():
                assert_localized(schema)
        components = {c["component"]: c for c in payload["components"]}
        pod = components["PODReducer"]["parameter_schema"]["properties"]["energy_threshold"]
        assert "99%" in pod["description_zh"] and pod["default"] == 0.99
        hpo = components["CNNFieldEncoder"]["parameter_schema"]["properties"]["hpo"]
        assert "不覆盖网络训练种子" in hpo["properties"]["seed"]["description_zh"]
        assert "1 至 128" in hpo["properties"]["search_space"]["properties"]["channels"]["items"]["items"]["description_zh"]
