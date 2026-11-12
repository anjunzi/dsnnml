"""Finite sealed architecture plans; no Torch or training required."""

import copy

import pytest

from dsnnml.domain.cnn_architecture import validate_cnn_definition
from dsnnml.domain.cnn_search import cnn_search_schema, plan_cnn_search
from tests.domain.test_cnn_architecture import definition, draft


def alternative():
    raw = draft()
    raw["component_version"] = "2"
    raw["architecture"]["blocks"][1]["out_channels"] = 8
    raw["architecture"]["global_pool"] = "max"
    return validate_cnn_definition(raw, require_digest=False)


def parameters(architectures=True):
    space = {"component_definition": [definition(), alternative()]} if architectures else {"lr": [0.001, 0.003]}
    return {"input_variables": ["x", "y"], "output_variables": ["z", "w"],
            "component_definition": definition(), "epochs": 2,
            "hpo": {"search_space": space, "max_trials": 2, "timeout_seconds": 120, "seed": 9}}


@pytest.mark.parametrize("architectures", [False, True])
def test_plan_is_deterministic_owned_and_preserves_identity(architectures):
    raw = parameters(architectures)
    if architectures:
        raw["hpo"]["search_space"]["lr"] = [.001, .003]
        raw["hpo"]["max_trials"] = 4
    before = copy.deepcopy(raw)
    trials = plan_cnn_search(raw)
    assert raw == before and trials == plan_cnn_search(raw)
    assert len(trials) == raw["hpo"]["max_trials"]
    assert all("hpo" not in p and "channels" not in p for p in trials)
    assert {p["component_definition"]["definition_sha256"] for p in trials} == (
        {definition()["definition_sha256"], alternative()["definition_sha256"]}
        if architectures else {definition()["definition_sha256"]})
    trials[0]["component_definition"]["architecture"]["blocks"][0]["out_channels"] = 99
    trials[0]["input_variables"].append("other")
    assert raw == before and trials[1]["input_variables"] == ["x", "y"]
    assert trials[1]["component_definition"]["architecture"]["blocks"][0]["out_channels"] == 4


@pytest.mark.parametrize("fault", ["channels", "kernel_size", "draft", "digest", "collision",
    "duplicate", "reordered_duplicate", "builtin_base", "null", "empty", "too_many", "unknown",
    "incremental", "over_budget", "bad_unselected", "axis_budget"])
def test_bad_architecture_plan_fails_before_sampling(fault):
    raw = parameters()
    space = raw["hpo"]["search_space"]
    choices = space["component_definition"]
    if fault in ("channels", "kernel_size"):
        space[fault] = [[4]] if fault == "channels" else [3]
    elif fault == "draft":
        choices[1].pop("definition_sha256")
    elif fault in ("digest", "bad_unselected"):
        choices[1]["architecture"]["blocks"][0]["activation"] = "tanh"
        raw["hpo"]["max_trials"] = 1  # Still validates the entire supplied list.
    elif fault == "collision":
        changed = alternative()
        changed.pop("definition_sha256")
        changed["component_version"] = "1"
        choices[1] = validate_cnn_definition(changed, require_digest=False)
    elif fault in ("duplicate", "reordered_duplicate"):
        choices[1] = copy.deepcopy(choices[0]) if fault == "duplicate" else dict(reversed(list(choices[0].items())))
    elif fault == "builtin_base":
        raw.pop("component_definition")
    elif fault == "null":
        choices[1] = None
    elif fault == "empty":
        space["component_definition"] = []
    elif fault == "too_many":
        space["component_definition"] *= 9
    elif fault == "unknown":
        space["architecture.blocks.0.out_channels"] = [4, 8]
    elif fault == "incremental":
        raw["incremental"] = {}
    elif fault == "over_budget":
        raw["epochs"] = 129
    elif fault == "axis_budget":
        huge = draft()
        huge["component_version"] = "wide"
        huge["architecture"]["blocks"][0].update(out_channels=512, kernel_size=7)
        choices[1] = validate_cnn_definition(huge, require_digest=False)
        raw["input_variables"] = ["x" + str(i) for i in range(256)]
    with pytest.raises(ValueError):
        plan_cnn_search(raw)


def test_schema_exposes_sealed_definition_choices_with_chinese_help():
    schema = cnn_search_schema()["properties"]["search_space"]["properties"]["component_definition"]
    assert schema["maxItems"] == 16 and schema["uniqueItems"]
    assert "definition_sha256" in schema["items"]["required"]
    assert schema["description_zh"]
