"""Internal architecture compilation and persisted suggestions, not training."""

import copy
from dataclasses import replace

import pytest

from dsnnml.domain.cnn_architecture import validate_cnn_definition
from dsnnml.service.tpe_journal import TPEProposalJournal
from dsnnml.service.tpe_order_contract import prepare_tpe_order
from dsnnml.service.tpe_schemas import CNNTPEParameters
from scripts.generate_cnn_nd_samples import parameters
from tests.service.test_tpe_admission import prepared


def architecture_order(tmp_path, dimension=2):
    order, _, _ = prepared(tmp_path)
    params = parameters(dimension)
    second = copy.deepcopy(params["component_definition"])
    second.pop("definition_sha256")
    second["component_version"] = "2"
    second["architecture"]["blocks"][0]["out_channels"] = 8
    second = validate_cnn_definition(second, require_digest=False)
    hpo = order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]
    hpo.update(search_space={"component_definition": [params["component_definition"], second]},
               max_trials=2, startup_trials=2)
    params["hpo"] = hpo
    order["recipe_snapshot"]["nodes"][0]["parameters"] = params
    return order


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_compile_architectures_is_owned_and_persisted_suggestion_reopens(tmp_path, dimension):
    order = architecture_order(tmp_path, dimension)
    before = copy.deepcopy(order)
    workspace = tmp_path / "compiled"
    workspace.mkdir()
    compiled = prepare_tpe_order(order, workspace, "architecture")
    assert order == before and not list(workspace.iterdir())
    spec = compiled["spec"]
    assert spec["version"] == "finite-tpe-architecture-replay-v1"
    choices = before["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["search_space"]["component_definition"]
    assert spec["space"]["component_definition"] == choices
    journal = TPEProposalJournal(tmp_path / "journal", "a" * 64)
    journal.initialize(spec)
    event = journal.propose(0)
    assert event["status"] == "append_event"
    assert event["event"]["params"]["component_definition"] in choices
    reopened = TPEProposalJournal(journal.directory, "a" * 64)
    assert reopened.propose(1) == {**event, "status": "resume_pending"}
    spec["space"]["component_definition"][0]["display_name"] = "caller mutation"
    assert reopened.read()["state"]["spec"]["space"]["component_definition"] == choices
    assert order == before
    from dsnnml.service.node_runner import NodeRuntimeResources
    from dsnnml.service.tpe_cnn_evidence import candidate_fingerprint
    from dsnnml.service.tpe_cnn_execution import _with_parameters

    params = {**compiled["parameters"], **event["event"]["params"]}
    fingerprint = candidate_fingerprint("a" * 64, event["event"], params)
    trial_root = tmp_path / "trial-001"
    trial_root.mkdir()
    trial = _with_parameters(compiled["context"], params)
    trial = replace(trial, execution_fingerprint=fingerprint,
        envelope=replace(trial.envelope, execution_fingerprint=fingerprint),
        runtime=NodeRuntimeResources.from_local_workspace("architecture", trial_root, device="cpu",
            metadata={"defer_cnn_checkpoint_cleanup": True}))
    reserved = reopened.reserve_cnn(1, trial)
    state = TPEProposalJournal(journal.directory, "a" * 64).read()["state"]
    assert state["epoch_budget"]["reservations"] == [reserved["reservation"]]
    assert reserved["reservation"]["parameters"]["component_definition"] == event["event"]["params"]["component_definition"]
    assert state["epoch_budget"]["reserved"] == params["epochs"]
    with pytest.raises(ValueError, match="already reserved"):
        reopened.reserve_cnn(2, trial)
    assert not list(trial_root.iterdir())  # Reservation does not train or write a checkpoint.


@pytest.mark.parametrize("fault", ["missing_base", "mixed_kernel", "conflict", "digest", "dimension"])
def test_compile_rejects_invalid_architecture_combinations_without_writes(tmp_path, fault):
    order = architecture_order(tmp_path)
    params = order["recipe_snapshot"]["nodes"][0]["parameters"]
    choices = params["hpo"]["search_space"]["component_definition"]
    if fault == "missing_base":
        params.pop("component_definition")
    elif fault == "mixed_kernel":
        params["hpo"]["search_space"]["kernel_size"] = [3]
    elif fault == "digest":
        choices[1]["architecture"]["blocks"][0]["out_channels"] = 9
    else:
        changed = copy.deepcopy(choices[1])
        changed.pop("definition_sha256")
        if fault == "conflict":
            changed["component_version"] = "1"
        else:
            changed = copy.deepcopy(parameters(1)["component_definition"])
            changed.pop("definition_sha256")
        choices[1] = validate_cnn_definition(changed, require_digest=False)
    before = copy.deepcopy(order)
    workspace = tmp_path / "must-stay-empty"
    workspace.mkdir()
    with pytest.raises(ValueError):
        prepare_tpe_order(order, workspace, "invalid")
    assert order == before and not list(workspace.iterdir())


def test_public_schema_preserves_definitions_without_proving_base_order(tmp_path):
    order = architecture_order(tmp_path)
    params = order["recipe_snapshot"]["nodes"][0]["parameters"]
    before = copy.deepcopy(params["hpo"])
    assert CNNTPEParameters.model_validate(params["hpo"]).model_dump() == before
    assert params["hpo"] == before
    params.pop("component_definition")
    with pytest.raises(ValueError):
        prepare_tpe_order(order, tmp_path / "run", "run")


@pytest.mark.parametrize("helper_name", ["partial", "completed", "third_candidate"])
def test_fault_workers_read_utf8_order_independently_of_host_locale(tmp_path, monkeypatch, helper_name):
    """Exercise the actual injected workers before training, even on UTF-8 hosts."""
    import json
    from pathlib import Path

    from dsnnml.service import tpe_cnn_execution
    from tests.service.test_tpe_architecture_execution import compiled_architecture
    from tests.service.test_tpe_nd_retry_api import _fail_inside_third_candidate
    from tests.service.test_tpe_supervision import _completed_tpe_failure, _partial_tpe_failure

    compiled = compiled_architecture(tmp_path, 2)
    context = compiled["context"]
    path = context.runtime.local_workspace() / "order.json"
    path.write_text(json.dumps(compiled["order"], ensure_ascii=False), encoding="utf-8")
    before = path.read_bytes()
    original_read = Path.read_text

    def legacy_locale_read(self, encoding=None, errors=None):
        if self == path and encoding is None:
            encoding = "gbk"
        return original_read(self, encoding=encoding, errors=errors)

    class ReachedTrainingBoundary(Exception):
        pass

    def do_not_train(actual_context, spec, **kwargs):
        assert actual_context.envelope.to_dict() == context.envelope.to_dict()
        assert spec == compiled["spec"]
        raise ReachedTrainingBoundary()

    monkeypatch.setattr(Path, "read_text", legacy_locale_read)
    monkeypatch.setattr(tpe_cnn_execution, "execute_tpe_cnn_trials", do_not_train)
    helper = {"partial": _partial_tpe_failure, "completed": _completed_tpe_failure,
              "third_candidate": _fail_inside_third_candidate}[helper_name]
    with pytest.raises(ReachedTrainingBoundary):
        helper(context)
    assert path.read_bytes() == before
    assert not (context.runtime.local_workspace() / "tpe").exists()
