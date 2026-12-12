"""Component catalog contracts shared with recipe editors and platform adapters."""

from dsnnml.domain.component_registry import (
    COMPONENT_CATALOG_SCHEMA_VERSION,
    component_catalog,
)


def _catalog():
    return {item.component: item.to_dict() for item in component_catalog()}


def test_catalog_has_one_versioned_parameter_definition():
    catalog = _catalog()

    assert COMPONENT_CATALOG_SCHEMA_VERSION == "2.0"
    assert len(catalog) == 18
    assert {"PODIdentification", "PODProjection"} <= set(catalog)
    pod = catalog["PODReducer"]
    assert all("parameters" not in item for item in catalog.values())
    assert set(pod["parameter_schema"]["properties"]) == {
        "energy_threshold", "n_modes", "columns", "time_column", "component_definition",
    }
    assert pod["parameter_schema"]["type"] == "object"
    assert pod["parameter_schema"]["additionalProperties"] is False
    assert pod["parameter_schema"]["properties"]["n_modes"] == {
        "type": ["integer", "null"],
        "default": None,
        "description_zh": "保留的降维模态数量；null 表示按累计能量阈值自动选择，显式指定时须满足数据可用秩等限制。",
    }
    assert pod["default_parameters"]["energy_threshold"] == 0.99


def test_image_catalog_exposes_only_fixed_classification_parameters():
    image = _catalog()["ResNet18ImageClassifier"]
    assert image["export_formats"] == ["onnx"]
    properties = image["parameter_schema"]["properties"]
    assert set(properties) == {"epochs", "batch_size", "lr", "seed"}
    for name, expected in {
        "epochs": ("integer", 1, 6, 1),
        "batch_size": ("integer", 4, 64, 32),
        "lr": ("number", 1e-5, 0.1, 0.01),
        "seed": ("integer", 0, 2147483647, 31),
    }.items():
        assert tuple(properties[name][key] for key in ("type", "minimum", "maximum", "default")) == expected
        assert properties[name]["description_zh"]
    assert len(image["node_contracts"]) == 1
    contract = image["node_contracts"][0]
    assert contract["execution_shapes"] == ["image_classification_v1"]
    assert contract["input_ports"][0]["artifact_formats"] == ["npz"]
    assert contract["output_ports"][0]["artifact_formats"] == ["onnx"]


def test_pod_reducer_declares_context_specific_ports_instead_of_one_global_pair():
    pod = _catalog()["PODReducer"]
    contracts = {item["contract_id"]: item for item in pod["node_contracts"]}

    assert pod["node_contracts_complete"] is True
    assert set(contracts) == {"standalone_reduction", "staged_field_encoder", "same_grid_temporal_projection"}
    assert contracts["standalone_reduction"]["recipe_ids"] == ["reduction-pod-v1"]
    assert contracts["standalone_reduction"]["input_ports"][0]["name"] == "snapshots"
    assert contracts["standalone_reduction"]["input_ports"][0][
        "artifact_formats"
    ] == ["parquet"]
    assert contracts["standalone_reduction"]["output_ports"][0]["name"] == "bundle"
    assert contracts["staged_field_encoder"]["recipe_ids"] == [
        "field-surrogate-staged-v1"
    ]
    assert contracts["staged_field_encoder"]["input_ports"][0][
        "artifact_formats"
    ] == ["npz"]
    assert contracts["staged_field_encoder"]["output_ports"][0]["name"] == (
        "coefficients"
    )


def test_every_declared_contract_parameter_exists_in_component_schema():
    for component in _catalog().values():
        property_names = set(component["parameter_schema"]["properties"])
        for contract in component["node_contracts"]:
            assert set(contract["parameter_names"]) <= property_names


def test_sac_declares_only_controlled_simulation_contract():
    catalog = _catalog()

    for name in (
        "SACAgent",
    ):
        assert catalog[name]["status"] == "production"
        assert catalog[name]["node_contracts_complete"] is True
        assert len(catalog[name]["node_contracts"]) == 1
        assert catalog[name]["node_contracts"][0]["execution_shapes"] == ["sac_simulation_v1"]
        assert catalog[name]["node_contracts"][0]["input_ports"][0]["name"] == "environment"


def test_rbf_lifter_exposes_complete_production_contract():
    rbf = _catalog()["RBFLifter"]

    assert rbf["status"] == "production"
    assert rbf["export_formats"] == ["onnx"]
    assert rbf["node_contracts_complete"] is True
    contract = rbf["node_contracts"][0]
    assert contract["contract_id"] == "standalone_spatial_reconstruction"
    assert contract["input_ports"][0]["name"] == "interpolation_data"
    assert contract["output_ports"][0]["name"] == "dense_field"


def test_anomaly_detector_exposes_offline_production_contract():
    detector = _catalog()["TransformerAnomalyDetector"]
    assert detector["status"] == "production"
    assert detector["export_formats"] == ["onnx"]
    assert detector["planned_formats"] == []
    assert detector["node_contracts_complete"] is True
    contract = detector["node_contracts"][0]
    assert contract["execution_shapes"] == ["anomaly_detection"]
    assert contract["recipe_ids"] == ["transformer-anomaly-v1"]
    assert contract["input_ports"][0]["name"] == "training_data"
    assert contract["output_ports"][0]["name"] == "anomaly_scores"
    assert detector["default_parameters"]["threshold_quantile"] == 0.99
    assert "seq_len" not in detector["default_parameters"]
    assert detector["parameter_schema"]["required"] == ["sensor_variables", "seq_len"]
