"""Strict custom physics construction and frozen parent snapshot checks."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from dsnnml.domain.lstm_architecture import validate_lstm_definition
from dsnnml.service.blackbox_execution import blackbox_constraints
from dsnnml.service.lstm_incremental import validate_lstm_parent
from dsnnml.service.lstm_snapshot import model_configuration
from dsnnml.training.builder import build_model
from dsnnml.training.config import PINNTrainConfig
from tests.domain.test_lstm_architecture import draft


def configuration():
    primary = SimpleNamespace(architecture="LSTMBlackbox",
        input_spec=SimpleNamespace(variables=[SimpleNamespace(name="T3"), SimpleNamespace(name="Wf")]),
        output_spec=SimpleNamespace(variables=[SimpleNamespace(name="T4")]),
        config={"component_definition": validate_lstm_definition(draft(), require_digest=False), "seq_len": 2})
    return SimpleNamespace(model=SimpleNamespace(primary=primary,
        pinn=PINNTrainConfig(enabled=True, equations=["temperature_bound", "mass_conservation"], lambda_pde=.1)))


@pytest.mark.parametrize("mode", ["unknown", "disabled", "diagnostic_only", "weight", "missing_variable"])
def test_direct_builder_and_service_do_not_silently_skip_physics(monkeypatch, mode):
    cfg = configuration()
    if mode == "unknown":
        cfg.model.pinn.equations = ["unknown"]
    elif mode == "disabled":
        cfg.model.pinn.enabled = False
    elif mode == "diagnostic_only":
        cfg.model.pinn.equations = ["mass_conservation"]
    elif mode == "weight":
        cfg.model.pinn.lambda_pde = 0
    else:
        cfg.model.primary.output_spec.variables[0].name = "other"
    monkeypatch.setattr("dsnnml.models.lstm_designed.build_designed_lstm",
                        lambda *a, **k: pytest.fail("invalid physics must reject before allocation"))
    with pytest.raises(ValueError):
        build_model(cfg)
    with pytest.raises(ValueError):
        blackbox_constraints(cfg, ["T3", "Wf"], [cfg.model.primary.output_spec.variables[0].name])


@pytest.mark.parametrize("mutation", [None, "identity", "width", "dropout", "weight", "equation", "unit"])
def test_custom_physics_parent_definition_and_preprocessing_frozen(mutation):
    cfg = configuration()
    model = build_model(cfg)
    config = model_configuration(model)
    prep = dict(pinn_enabled=True, pinn_equations=["temperature_bound", "mass_conservation"], pinn_lambda=.1,
                input_units=["K", "kg/s"], output_units=["K"])
    payload = dict(schema_version="1.0", kind="inference_snapshot", component="LSTMBlackbox",
        model_config=deepcopy(config), preprocessing=deepcopy(prep), state_dict=model.state_dict(),
        dataset_fingerprint={"kind": "lstm-window-tensors-v1", "sha256": "a" * 64})
    if mutation == "identity":
        definition = deepcopy(config["component_definition"])
        definition.pop("definition_sha256")
        definition["component_version"] = "2"
        config["component_definition"] = validate_lstm_definition(definition, require_digest=False)
    elif mutation == "width":
        config["hidden_dims"] = [4, 4]
    elif mutation == "dropout":
        config["dropout"] = .4
    elif mutation == "weight":
        prep["pinn_lambda"] = .2
    elif mutation == "equation":
        prep["pinn_equations"] = ["energy_conservation"]
    elif mutation == "unit":
        prep["input_units"][0] = "C"
    fingerprint = {"kind": "lstm-window-tensors-v1", "sha256": "b" * 64}
    if mutation is None:
        assert validate_lstm_parent(payload, config, prep, model.state_dict(), fingerprint) is payload["state_dict"]
    else:
        with pytest.raises(ValueError):
            validate_lstm_parent(payload, config, prep, model.state_dict(), fingerprint)
