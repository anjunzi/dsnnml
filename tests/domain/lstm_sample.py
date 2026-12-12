"""Pure saved-component samples shared by domain, HTTP and installed acceptance."""

from dsnnml.domain.lstm_architecture import validate_lstm_definition


def draft():
    return {"schema_version": "1.0", "component_id": "custom:lstm-small",
            "component_version": "1", "display_name": "小型时序组件",
            "base_component": "LSTMBlackbox", "architecture": {
                "contract": "lstm-stacked-v1", "hidden_dims": [8, 4], "dropout": 0}}


def cnn_temporal_parameters():
    definition = draft()
    definition["architecture"].update(hidden_dims=[4, 3], dropout=.2)
    pinned = validate_lstm_definition(definition, require_digest=False)
    return {"component_definition": pinned, "epochs": 2}
