"""Admission for one fixed jointly trained temporal composite, not arbitrary DAGs."""

from dsnnml.domain.temporal_graph import DATA_PARAMETERS, NETWORK_PARAMETERS, _integer, _number

JOINT_PARAMETERS = DATA_PARAMETERS | NETWORK_PARAMETERS | {
    "n_modes", "energy_threshold", "decoder_hidden"}


def validate_joint_allocation(dimension, rank, hidden):
    if dimension * (rank + hidden + 3) > 4_000_000:
        raise ValueError("joint field decoder exceeds allocation budget")


def validate_joint_parameters(parameters):
    if not isinstance(parameters, dict) or set(parameters) - JOINT_PARAMETERS:
        raise ValueError("unsupported JointTemporalField parameter")
    _integer("checkpoint_interval_batches", parameters.get("checkpoint_interval_batches", 0), 0)
    for name in ("point_ids", "field_variables"):
        values = parameters.get(name)
        if (not isinstance(values, list) or not values or any(
                not isinstance(v, str) or not v.strip() or v != v.strip() for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(name + " requires unique nonempty trimmed names")
    for name, default, maximum in (("sequence_length", None, 1024), ("stride", 1, 1024),
                                  ("epochs", 4, 256), ("batch_size", 8, 1024), ("decoder_hidden", 16, 256)):
        value = parameters.get(name, default)
        _integer(name, value, 1)
        if value > maximum:
            raise ValueError(name + " exceeds the controlled joint budget")
    _integer("seed", parameters.get("seed", 42), 0)
    if parameters.get("seed", 42) >= 2**32:
        raise ValueError("seed must be below 2**32")
    hidden = parameters.get("hidden_dims", [16])
    if not isinstance(hidden, list) or not 1 <= len(hidden) <= 4 or any(type(v) is not int or not 1 <= v <= 256 for v in hidden):
        raise ValueError("hidden_dims requires one to four widths in [1,256]")
    for name, default in (("lr", .001), ("dropout", 0.), ("energy_threshold", .99),
                          ("train_fraction", .7), ("validation_fraction", .15)):
        _number(name, parameters.get(name, default))
    if not 0 < parameters.get("lr", .001) <= 1 or not 0 <= parameters.get("dropout", 0.) < 1:
        raise ValueError("invalid joint learning rate or dropout")
    if not 0 < parameters.get("energy_threshold", .99) <= 1:
        raise ValueError("invalid POD energy threshold")
    train, validation = parameters.get("train_fraction", .7), parameters.get("validation_fraction", .15)
    if not 0 < train < 1 or not 0 < validation < 1 or train + validation >= 1:
        raise ValueError("invalid joint temporal split fractions")
    if parameters.get("n_modes") is not None:
        _integer("n_modes", parameters["n_modes"], 1)
