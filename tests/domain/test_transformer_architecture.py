import pytest

from dsnnml.domain.transformer_architecture import (
    transformer_architecture_plan,
    validate_transformer_definition,
)


def draft():
    return {"schema_version": "1.0", "component_id": "custom:transformer-small",
            "component_version": "1", "display_name": "小型整窗异常检测",
            "base_component": "TransformerAnomalyDetector",
            "architecture": {"contract": "transformer-reconstruction-v1", "d_model": 8,
                             "n_heads": 2, "n_layers": 1, "ffn_dim": 16, "max_len": 16, "dropout": 0}}


def test_identity_and_actual_parameter_count():
    from dsnnml.models.transformer_anomaly import (
        TransformerAnomalyConfig,
        TransformerAnomalyDetector,
    )

    raw = draft()
    pinned = validate_transformer_definition(raw, require_digest=False)
    assert validate_transformer_definition(pinned) == pinned
    raw["architecture"]["d_model"] = 16
    assert pinned["architecture"]["d_model"] == 8
    plan = transformer_architecture_plan(pinned, 3, 8)
    args = {k: v for k, v in pinned["architecture"].items() if k != "contract"}
    model = TransformerAnomalyDetector(TransformerAnomalyConfig(n_sensors=3, **args))
    assert plan["parameter_count"] == sum(p.numel() for p in model.parameters())
    assert plan["attention_score_elements_per_sample"] == 128


@pytest.mark.parametrize("field,value", [("d_model", True), ("d_model", 7), ("n_heads", 0),
    ("n_layers", 9), ("dropout", float("nan")), ("dropout", True), ("max_len", 1), ("unknown", 1)])
def test_invalid_structure(field, value):
    raw = draft()
    raw["architecture"][field] = value
    with pytest.raises(ValueError):
        validate_transformer_definition(raw, require_digest=False)


def test_window_and_identity():
    pinned = validate_transformer_definition(draft(), require_digest=False)
    with pytest.raises(ValueError):
        transformer_architecture_plan(pinned, 3, 17)
    pinned["component_version"] = "2"
    with pytest.raises(ValueError, match="sha256"):
        validate_transformer_definition(pinned)


def test_parameter_and_attention_budgets():
    raw = draft()
    raw["architecture"].update(d_model=512, n_heads=16, n_layers=8, ffn_dim=2048)
    with pytest.raises(ValueError, match="budget"):
        transformer_architecture_plan(validate_transformer_definition(raw, require_digest=False), 3, 8)
    raw = draft()
    raw["architecture"].update(max_len=4096)
    with pytest.raises(ValueError, match="budget"):
        transformer_architecture_plan(validate_transformer_definition(raw, require_digest=False), 3, 4096)
