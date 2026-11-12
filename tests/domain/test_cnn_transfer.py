import copy

import pytest

from dsnnml.domain.cnn_architecture import validate_cnn_definition
from dsnnml.domain.cnn_transfer import CONTRACT, cnn_architecture, validate_cnn_transfer
from dsnnml.domain.incremental import validate_incremental
from tests.domain.test_cnn_architecture import draft
from tests.domain.test_cnn_update import policy


def transfer(mapping=None):
    return {"contract": CONTRACT, "initialization": "pytorch_default_seeded", "module_mapping":
            [{"source": "blocks.0", "target": "blocks.0"}] if mapping is None else mapping}


def convert(parameters, *, change="head", mapping=None, update=None):
    result = copy.deepcopy(parameters)
    value = draft()
    value["component_id"], value["component_version"] = "custom:transferred", "2"
    value["architecture"] = cnn_architecture(parameters)
    if change == "head":
        value["architecture"]["head"] = {"hidden_dims": [3], "activation": "tanh", "dropout": .2}
    elif change == "width":
        value["architecture"]["blocks"][-1]["out_channels"] += 1
    result.pop("channels", None)
    result.pop("kernel_size", None)
    result["component_definition"] = validate_cnn_definition(value, require_digest=False)
    result.setdefault("incremental", {}).update(transfer=transfer(mapping), update_policy=update or policy("all", "update_selected"))
    return result


def source():
    return {"input_variables": ["x", "y"], "output_variables": ["z"], "grid_height": 3, "grid_width": 4,
            "channels": [4, 8], "kernel_size": 3}


@pytest.mark.parametrize("bad", [None, {}, [], {**transfer(), "extra": True}, {**transfer(), "contract": "unknown"},
    {**transfer(), "initialization": "zeros"}, transfer([]), transfer([{"source": "blocks.0", "target": "head"}]),
    transfer([{"source": "blocks.0", "target": "blocks.00"}]), transfer([{"source": True, "target": "head"}]),
    transfer([{"source": "blocks.0", "target": "blocks.9"}]), transfer([{"source": "blocks.9", "target": "blocks.0"}]),
    transfer([{"source": "blocks.0", "target": "blocks.0"}] * 2), transfer([{"source": "head"}]),
])
def test_invalid_transfer_rejected(bad):
    parent = source()
    target = convert(parent)
    with pytest.raises(ValueError):
        validate_cnn_transfer(bad, target, parent)


@pytest.mark.parametrize("change", ["activation", "kernel_size", "batch_norm", "out_channels", "input_variables", "grid_width"])
def test_shape_alone_is_not_compatibility(change):
    parent = source()
    target = convert(parent)
    if change in ("input_variables", "grid_width"):
        parent[change] = ["a", "b"] if change == "input_variables" else 5
    else:
        value = copy.deepcopy(target["component_definition"])
        value.pop("definition_sha256")
        value["architecture"]["blocks"][0][change] = {"activation": "tanh", "kernel_size": 1, "batch_norm": False, "out_channels": 5}[change]
        target["component_definition"] = validate_cnn_definition(value, require_digest=False)
    with pytest.raises(ValueError):
        validate_cnn_transfer(target["incremental"]["transfer"], target, parent)


def test_new_modules_cannot_be_frozen_and_new_bn_must_update():
    parent = source()
    for selected in (policy(), policy("all", "freeze")):
        target = convert(parent, update=selected)
        with pytest.raises(ValueError, match="new"):
            validate_cnn_transfer(target["incremental"]["transfer"], target, parent)


def test_valid_complete_backbone_reuse_allows_head_only_and_frozen_bn():
    parent = source()
    target = convert(parent, mapping=[{"source": "blocks." + str(i), "target": "blocks." + str(i)} for i in range(2)], update=policy())
    assert validate_cnn_transfer(target["incremental"]["transfer"], target, parent) == target["incremental"]["transfer"]


def test_noncnn_cannot_accept_transfer():
    spec = {"parent_job_id": "parent", "checkpoint_sha256": "a" * 64, "model_sha256": "b" * 64,
            "reason": "test", "transfer": transfer(), "update_policy": policy()}
    for component in ("LSTMBlackbox", "TransformerAnomalyDetector", "GNNTopologyModel", "FieldSurrogate"):
        with pytest.raises(ValueError):
            validate_incremental(spec, component=component)


def test_custom_target_identity_must_change():
    parent = convert(source())
    target = copy.deepcopy(parent)
    with pytest.raises(ValueError, match="new component ID or version"):
        validate_cnn_transfer(target["incremental"]["transfer"], target, parent)
