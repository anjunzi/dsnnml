"""Shared EWC schema/policy and recovery rejection checks, no training."""

import copy

import pytest
import torch

from dsnnml.domain.cnn_ewc import validate_cnn_ewc
from dsnnml.domain.incremental import validate_incremental
from dsnnml.service.cnn_ewc import validate_ewc_restore
from dsnnml.service.schemas import CnnEwcRequest
from tests.service import test_cnn_ewc as fixtures
from tests.service.test_cnn_ewc import prepare


@pytest.fixture
def case(tmp_path):
    return fixtures.case.__wrapped__(tmp_path)


def policy(case):
    return {"old_training_data": case[3], "lambda_ewc": 2., "sample_count": 3, "batch_size": 2}


def test_schema_and_domain_agree(case):
    spec = CnnEwcRequest(**policy(case)).model_dump()
    validate_cnn_ewc(spec, case[2])
    assert all(field.description for field in CnnEwcRequest.model_fields.values())


@pytest.mark.parametrize("field,value", [("lambda_ewc", True), ("lambda_ewc", 0),
    ("lambda_ewc", float("inf")), ("sample_count", True), ("sample_count", 1025), ("batch_size", 33)])
def test_invalid_policy_both_paths(case, field, value):
    spec = policy(case)
    spec[field] = value
    with pytest.raises(ValueError):
        validate_cnn_ewc(spec)
    with pytest.raises(ValueError):
        CnnEwcRequest(**spec)


@pytest.mark.parametrize("change", ["no_assessment", "transfer", "other_component"])
def test_incompatible_combination(case, change):
    spec = {"parent_job_id": "parent", "checkpoint_sha256": "a" * 64,
            "model_sha256": "b" * 64, "reason": "test", "ewc": policy(case),
            "assessment": {"retention_data": case[3], "adaptation_data": case[3]}}
    if change == "no_assessment":
        del spec["assessment"]
    if change == "transfer":
        spec["transfer"] = {}
    with pytest.raises(ValueError, match="EWC"):
        validate_incremental(spec, component="LSTMBlackbox" if change == "other_component" else "CNNFieldEncoder")


@pytest.mark.parametrize("change", ["state", "evidence", "missing", "count", "empty", "runtime", "runtime_type"])
def test_restore_refuses_changed_importance(case, change):
    ewc, evidence = prepare(case)
    payload = {"ewc_state": ewc.state_dict(), "ewc_evidence": copy.deepcopy(evidence)}
    validate_ewc_restore(payload, ewc, evidence)
    if change == "state":
        next(iter(payload["ewc_state"]["fisher"].values())).add_(1)
    elif change == "evidence":
        payload["ewc_evidence"]["sample_count"] += 1
    elif change == "missing":
        del payload["ewc_state"]
    elif change == "count":
        payload["ewc_state"]["batches_seen"] += 1
    elif change == "runtime":
        payload["ewc_evidence"]["runtime"]["torch_threads"] += 1
    elif change == "runtime_type":
        payload["ewc_evidence"]["runtime"]["mkldnn_enabled"] = int(payload["ewc_evidence"]["runtime"]["mkldnn_enabled"])
    else:
        payload["ewc_state"].update(anchor={}, fisher={}, batches_seen=0)
    old = ewc.state_dict()
    with pytest.raises(ValueError):
        validate_ewc_restore(payload, ewc, evidence)
    assert all(torch.equal(tensor, ewc.state.anchor[name]) for name, tensor in old["anchor"].items())
