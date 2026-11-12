"""File-only synthetic SAC candidate checks; no fit, optimizer or Run."""

from copy import deepcopy

import numpy as np
import onnx  # noqa: F401 -- Windows native import order
import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.sac_candidate_request import resolve_sac_candidate_request
from dsnnml.domain.sac_semantics import validate_control_semantics
from dsnnml.service.sac_candidate_data import inspect_sac_candidate_data
from tests.domain.test_sac_semantics import declaration
from tests.models.test_sac_designed import definition
from tests.service.test_sac_simulation import environment


@pytest.fixture(params=["preset", "designed"])
def materials(tmp_path, request):
    parent = environment(tmp_path / "parent.npz").to_dict()
    semantics = declaration()
    semantics["state_variables"] = semantics["state_variables"][:1]
    parent["metadata"]["control_semantics"] = semantics
    with np.load(tmp_path / "parent.npz", allow_pickle=False) as source:
        arrays = {key: source[key].copy() for key in source.files}
    for key in arrays:
        if key.endswith("initial_states"):
            arrays[key] *= .7
    path = tmp_path / "candidate.npz"
    np.savez(path, **arrays)
    candidate = ArtifactRef.from_local_file("candidate-data", path, kind="dataset", format="npz",
        metadata=deepcopy(parent["metadata"])).to_dict()
    params = dict(episodes=2, horizon=4, batch_size=2)
    if request.param == "preset":
        params["hidden"] = 4
    else:
        params["component_definition"] = definition([4], [5])
    order = dict(order_id="parent-order", recipe_snapshot={"nodes": [{"node_id": "agent", "parameters": params}]},
                 data_bindings={"agent.environment": parent})
    observation = dict(numerical_status="verified", order_id="parent-order",
        environment_sha256=parent["checksum"].split(":")[1],
        control_semantics_sha256=validate_control_semantics(semantics, 1, 1)["sha256"])
    request = dict(schema_version="1.0", environment=candidate,
                   parameters=dict(episodes=2, horizon=4, batch_size=2, lr=.0001, seed=19))
    return order, observation, request, arrays, path


def test_valid_data_and_parameter_resolution_do_not_mutate_or_train(materials, monkeypatch):
    from dsnnml.training import sac_offline

    monkeypatch.setattr(sac_offline, "fit_sac", lambda *a, **k: pytest.fail("preflight cannot train"))
    order, observation, request, _, _ = materials
    before = deepcopy((order, observation, request))
    result = inspect_sac_candidate_data(order, observation, request)
    assert result["data_status"] == "verified" and result["submission_status"] == "not_available"
    assert result["parameters"]["lr"] == .0001
    assert result["parameters"]["gamma"] == .99 and result["parameters"]["tau"] == .005
    assert before == (order, observation, request)


def test_request_resolution_does_not_read_files(materials, monkeypatch):
    order, _, request, _, _ = materials
    monkeypatch.setattr(ArtifactRef, "local_path", lambda *a, **k: pytest.fail("contract cannot access files"))
    parameters, artifact = resolve_sac_candidate_request(request, order["recipe_snapshot"]["nodes"][0]["parameters"])
    assert parameters["seed"] == 19 and artifact.artifact_id == "candidate-data"


@pytest.mark.parametrize("fault", ["valid", "boolean", "string", "missing", "frozen", "extra", "infinite"])
def test_public_preview_schema(materials, fault):
    from pydantic import ValidationError

    from dsnnml.service.schemas import SACCandidateValidationRequest

    request = materials[2]
    if fault == "valid":
        parsed = SACCandidateValidationRequest(**request).model_dump()
        expected = deepcopy(request)
        expected["parameters"]["checkpoint_interval_steps"] = None
        assert parsed == expected
        parent_parameters = materials[0]["recipe_snapshot"]["nodes"][0]["parameters"]
        assert resolve_sac_candidate_request(parsed, parent_parameters) == resolve_sac_candidate_request(
            request, parent_parameters)
        schema = SACCandidateValidationRequest.model_json_schema()
        assert schema["additionalProperties"] is False
        assert set(schema["$defs"]["SACCandidateParameters"]["required"]) == {
            "episodes", "horizon", "batch_size", "lr", "seed"}
        return
    if fault == "boolean":
        request["parameters"]["episodes"] = True
    elif fault == "string":
        request["parameters"]["lr"] = "0.001"
    elif fault == "missing":
        request["parameters"].pop("seed")
    elif fault == "frozen":
        request["parameters"]["tau"] = .01
    elif fault == "extra":
        request["device"] = "cuda"
    else:
        request["parameters"]["lr"] = float("inf")
    with pytest.raises(ValidationError):
        SACCandidateValidationRequest(**request)


@pytest.mark.parametrize("fault", ["gamma", "tau", "component_definition", "hidden", "epochs", "overrides",
                                   "missing_seed", "bool_episodes", "budget", "remote", "extra"])
def test_request_rejects_ambiguous_or_frozen_fields(materials, fault):
    order, _, request, _, _ = materials
    if fault == "missing_seed":
        request["parameters"].pop("seed")
    elif fault == "bool_episodes":
        request["parameters"]["episodes"] = True
    elif fault == "budget":
        request["parameters"].update(episodes=256, horizon=256)
    elif fault == "remote":
        request["environment"]["uri"] = "https://example.com/data.npz"
    elif fault == "extra":
        request["parent_path"] = "external-parent"
    else:
        request["parameters"][fault] = 1
    with pytest.raises(ValueError):
        resolve_sac_candidate_request(request, order["recipe_snapshot"]["nodes"][0]["parameters"])


@pytest.mark.parametrize("fault", ["semantics", "dynamics", "overlap", "split_overlap", "checksum", "owner"])
def test_invalid_data_fails_closed(materials, fault):
    order, observation, request, arrays, path = materials
    if fault == "semantics":
        request["environment"]["metadata"]["control_semantics"]["time_step_seconds"] = 2
    elif fault == "owner":
        observation["order_id"] = "other"
    elif fault == "checksum":
        request["environment"]["checksum"] = "sha256:" + "0" * 64
    else:
        if fault == "dynamics":
            arrays["B"] *= .5
        elif fault == "split_overlap":
            arrays["test_initial_states"][0] = arrays["train_initial_states"][0]
        else:
            parent_path = ArtifactRef.from_value(order["data_bindings"]["agent.environment"]).local_path()
            with np.load(parent_path, allow_pickle=False) as parent:
                arrays["test_initial_states"][0] = parent["train_initial_states"][0]
        np.savez(path, **arrays)
        request["environment"]["checksum"] = ArtifactRef.from_local_file("changed", path).checksum
    with pytest.raises(ValueError):
        inspect_sac_candidate_data(order, observation, request)
