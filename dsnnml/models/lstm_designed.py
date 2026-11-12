"""Construction adapter for the controlled standalone custom LSTM path."""

import copy

from dsnnml.domain.lstm_architecture import lstm_architecture_plan
from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig


def build_designed_lstm(definition, *, input_variables, output_variables, seq_len,
                        statistics=None):
    """Build the existing causal model from one pinned architecture authority.

    No optimizer, data access, training or execution admission. Statistics must
    be supplied by a trusted caller; they cannot override structural parameters.
    """
    for names in (input_variables, output_variables):
        if (not isinstance(names, list) or not 1 <= len(names) <= 4096
                or any(not isinstance(name, str) or not name.strip() for name in names)
                or len({name.strip() for name in names}) != len(names)):
            raise ValueError("variables must be nonempty unique names")
    if type(seq_len) is not int or seq_len < 1:
        raise ValueError("seq_len must be a positive integer")
    plan = lstm_architecture_plan(definition, len(input_variables), len(output_variables))
    pinned = plan["definition"]
    stats = {} if statistics is None else copy.deepcopy(statistics)
    allowed = {"input_mean", "input_std", "output_mean", "output_std"}
    if not isinstance(stats, dict) or (stats and set(stats) != allowed):
        raise ValueError("statistics require all four normalization fields only")
    if stats:
        import math

        for name, values in stats.items():
            count = len(input_variables) if name.startswith("input_") else len(output_variables)
            if (not isinstance(values, list) or len(values) != count
                    or any(type(v) not in (float, int) or not math.isfinite(v)
                           or (name.endswith("std") and v <= 0) for v in values)):
                raise ValueError("invalid normalization " + name)
    model = LSTMBlackbox(LSTMBlackboxConfig(
        input_dim=len(input_variables), output_dim=len(output_variables),
        input_variables=list(input_variables), output_variables=list(output_variables),
        hidden_dims=list(pinned["architecture"]["hidden_dims"]),
        dropout=pinned["architecture"]["dropout"], seq_len=seq_len, **stats))
    model.component_definition = pinned
    return model
