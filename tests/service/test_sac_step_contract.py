"""Pure SAC step configuration contracts; no model or worker construction."""

from copy import deepcopy

import pytest

from dsnnml.domain.sac_candidate_request import candidate_request_parameters
from dsnnml.domain.sac_contract import sac_parameters
from dsnnml.service.compute_device import ComputeDeviceError, ensure_candidate_device
from dsnnml.service.sac_candidate_order import _digest, prepare_sac_candidate_order
from dsnnml.service.sac_candidate_parent_contract import candidate_parent_contract
from dsnnml.service.schemas import SACCandidateParameters
from tests.service.test_sac_candidate_order import inputs as inputs  # noqa: F401


@pytest.mark.parametrize("parent_interval", [None, 3])
@pytest.mark.parametrize("child_interval", ["omitted", None, 0, 1])
def test_candidate_resolved_interval_and_request_binding(inputs, parent_interval, child_interval):  # noqa: F811
    parent, request, report, runtime = deepcopy(inputs)
    if parent_interval is not None:
        parent["order"]["recipe_snapshot"]["nodes"][0]["parameters"]["checkpoint_interval_steps"] = parent_interval
    if child_interval != "omitted":
        request["parameters"]["checkpoint_interval_steps"] = child_interval
    parsed = SACCandidateParameters(**request["parameters"])
    assert parsed.checkpoint_interval_steps == (None if child_interval == "omitted" else child_interval)
    prepared = prepare_sac_candidate_order(parent, request, report, runtime, idempotency_key="step-contract")
    parameters, spec = candidate_parent_contract(prepared["order"])
    assert parameters.get("checkpoint_interval_steps", 0) == (
        child_interval if child_interval not in (None, "omitted") else parent_interval or 0)
    if child_interval == "omitted":
        explicit_null = deepcopy(request)
        explicit_null["parameters"]["checkpoint_interval_steps"] = None
        assert prepare_sac_candidate_order(parent, explicit_null, report, runtime,
                                          idempotency_key="step-contract") == prepared
    canonical = {**request, "parameters": candidate_request_parameters(parameters)}
    assert spec["request_sha256"] == _digest(canonical)


@pytest.mark.parametrize("bad", [True, -1, 1.5, "1"])
def test_bad_interval_rejected(bad):
    with pytest.raises(ValueError):
        sac_parameters({"checkpoint_interval_steps": bad})
    with pytest.raises(ValueError):
        SACCandidateParameters(episodes=2, horizon=4, batch_size=2, lr=.001, seed=1, checkpoint_interval_steps=bad)


@pytest.mark.parametrize("device", ["auto", "cuda:0"])
def test_step_configuration_rejects_nonexplicit_cpu(device):
    with pytest.raises(ComputeDeviceError):
        ensure_candidate_device({"nodes": [{"component": "SACAgent", "parameters": {"checkpoint_interval_steps": 1}}]}, device)
