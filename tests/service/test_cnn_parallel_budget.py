"""Inherited budget arithmetic only, not checkpoint import or training."""

import copy

import pytest

from dsnnml.service.cnn_parallel_source import inspect_parallel_source
from tests.service.test_cnn_parallel_journal import journal, source_context


def plan(instance):
    return {"search_identity": instance.state["search_identity"], "source_run_id": "parent",
        "source_journal_sha256": "a" * 64, "prior_reserved_epochs": 2, "prior_elapsed_seconds": 10.,
        "actions": [{"trial": 1, "action": "resume", "additional_reserved_epochs": 1, "required_progress": [1, 0]},
                    {"trial": 2, "action": "start", "additional_reserved_epochs": 2, "required_progress": None}]}


def test_inherited_budget_survives_failure_and_reader_recomputes(tmp_path):
    instance = journal(tmp_path)
    inherited = plan(instance)
    instance.inherit_budget(inherited)
    inherited["prior_reserved_epochs"] = 0
    assert instance.state["reserved_epochs"] == 2
    instance.reserve(2)
    assert instance.state["reserved_epochs"] == 4
    instance.reserve(1)
    assert instance.state["reserved_epochs"] == 5
    instance.finish("failed")
    state = inspect_parallel_source(instance.attempt, source_context())["state"]
    assert state["reserved_epochs"] == 5
    assert state["elapsed_seconds"] == 10 + state["attempt_elapsed_seconds"]


@pytest.mark.parametrize("mutation", ["charge", "overflow", "same_run", "progress"])
def test_invalid_inheritance_leaves_original_journal(tmp_path, mutation):
    instance = journal(tmp_path)
    request = copy.deepcopy(plan(instance))
    if mutation == "charge":
        request["actions"][0]["additional_reserved_epochs"] = 0
    elif mutation == "overflow":
        request["prior_reserved_epochs"] = 256
    elif mutation == "same_run":
        request["source_run_id"] = "run"
    else:
        request["actions"][0]["required_progress"] = [0, 0]
    original = instance.path.read_bytes()
    with pytest.raises(ValueError):
        instance.inherit_budget(request)
    assert instance.path.read_bytes() == original


def test_inheritance_cannot_reset_existing_reservations(tmp_path):
    instance = journal(tmp_path)
    instance.inherit_budget(plan(instance))
    with pytest.raises(ValueError, match="precede"):
        instance.inherit_budget(plan(instance))
    instance.reserve(1)
    assert instance.state["reserved_epochs"] == 3
