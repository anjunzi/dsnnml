from copy import deepcopy

import numpy as np
import pytest
import torch

from dsnnml.service.field_candidate_snapshot import (
    save_field_candidate_snapshot,
    validate_field_candidate_snapshot,
)
from dsnnml.training.field_candidate import (
    field_parent_identity,
    fit_field_candidate,
    validate_field_candidate_arrays,
)
from dsnnml.training.field_candidate_identity import validate_field_training_evidence
from dsnnml.training.field_inherited_evidence import (
    inherited_field_evidence,
    validate_field_source_evidence,
)
from tests.service.test_field_snapshot import fitted  # noqa: F401
from tests.training.test_field_candidate import case, train  # noqa: F401


@pytest.fixture
def saved(tmp_path, case, fitted):  # noqa: F811
    result = train(case)
    path = save_field_candidate_snapshot(tmp_path / "candidate.pt", result, case[0], case[1], fitted[1], case[3],
                                         node_id="surrogate", execution_fingerprint="b" * 64)
    return torch.load(path, map_location="cpu", weights_only=True), result


def validate(payload):
    return validate_field_candidate_snapshot(payload, node_id="surrogate", execution_fingerprint="b" * 64)


def test_roundtrip_keeps_root_fit_separate_from_candidate_data(saved):
    payload, result = saved
    model = validate(payload)
    assert payload["normalization_policy"] == "frozen_parent_pod_rbf_and_normalization"
    assert payload["root_fit"]["training_evidence"]["dataset_fingerprint"] != payload["context"]["dataset_fingerprint"]
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, result.model.state_dict()[name], rtol=0, atol=0)


@pytest.mark.parametrize("problem", ["schema", "root", "buffer", "history", "budget", "fingerprint", "spatial", "rows"])
def test_tampered_candidate_artifact_rejected(saved, problem):
    payload = deepcopy(saved[0])
    if problem == "schema":
        payload["schema"] = "ordinary"
    elif problem == "root":
        payload["root_fit"]["fit_report"]["n_snapshots"] += 1
    elif problem == "buffer":
        payload["state_dict"]["lstm.input_mean"] += 1
    elif problem == "history":
        payload["history"] = []
    elif problem == "budget":
        payload["context"]["budget"]["epochs"] = True
    elif problem == "fingerprint":
        payload["execution_fingerprint"] = "a" * 64
    elif problem == "spatial":
        payload["context"]["dataset_fingerprint"]["spatial_sha256"] = "0" * 64
    else:
        payload["candidate_rows"] = 41
    with pytest.raises(ValueError):
        validate(payload)


def test_three_generations_keep_one_root_and_resume_exactly(tmp_path, saved, case, monkeypatch):  # noqa: F811
    first, _ = saved
    parent = validate(first)
    evidence = inherited_field_evidence(first)
    assert evidence["dataset_fingerprint"] == first["context"]["dataset_fingerprint"]
    assert evidence["dataset_fingerprint"] != first["root_fit"]["training_evidence"]["dataset_fingerprint"]
    # A different root dataset does NOT make the immediate parent's data new.
    with pytest.raises(ValueError, match="new actual"):
        validate_field_candidate_arrays(parent, evidence, case[3], 8)
    arrays = {name: np.concatenate([value, value[:10]]) if name.endswith("fields") or name == "conditions"
              else value.copy() for name, value in case[3].items()}
    arrays["coarse_fields"][:35] += .1
    before = deepcopy(parent.state_dict())
    originals = [p.detach().clone() for p in parent.lstm.parameters()]
    captured, checkpoints = [], []
    adam = torch.optim.AdamW

    def observe_optimizer(parameters, *args, **kwargs):
        parameters = list(parameters)
        captured.append([p.detach().clone() for p in parameters])
        return adam(parameters, *args, **kwargs)

    def no_refit(*args, **kwargs):
        raise AssertionError("inherited training must not fit POD/RBF")

    monkeypatch.setattr(torch.optim, "AdamW", observe_optimizer)
    monkeypatch.setattr(type(parent.pod), "fit", no_refit)
    monkeypatch.setattr(type(parent.rbf), "fit", no_refit)
    options = dict(epochs=2, batch_size=8, candidate_id="candidate-2", seed=11)
    second = fit_field_candidate(parent, evidence, arrays, on_epoch=checkpoints.append, **options)
    recovered = fit_field_candidate(parent, evidence, arrays, resume=checkpoints[0], **options)
    assert recovered.resumed_from_epoch == 1 and recovered.history == second.history
    assert all(torch.equal(a, b) for a, b in zip(captured[0], originals))
    assert second.parent_identity == field_parent_identity(parent, evidence)
    for name, value in second.model.state_dict().items():
        assert torch.equal(value, recovered.model.state_dict()[name])
        assert torch.equal(before[name], parent.state_dict()[name])
    second_path = save_field_candidate_snapshot(tmp_path / "2", second, parent, evidence,
        first["root_fit"]["fit_report"], arrays, node_id="surrogate", execution_fingerprint="b" * 64,
        root_fit=first["root_fit"])
    payload = torch.load(second_path, weights_only=True, map_location="cpu")
    second_parent = validate(payload)
    second_evidence = inherited_field_evidence(payload)
    assert second_evidence["rows"] == 50
    assert payload["root_fit"]["training_evidence"]["rows"] == 40
    arrays["coarse_fields"][:35] += .15
    third = fit_field_candidate(second_parent, second_evidence, arrays, **{**options, "candidate_id": "candidate-3"})
    path = save_field_candidate_snapshot(tmp_path / "3", third, second_parent, second_evidence,
        payload["root_fit"]["fit_report"], arrays, node_id="surrogate", execution_fingerprint="b" * 64,
        root_fit=payload["root_fit"])
    last = torch.load(path, weights_only=True, map_location="cpu")
    validate(last)
    assert first["root_fit"] == payload["root_fit"] == last["root_fit"]
    assert first["frozen_identity"] == payload["frozen_identity"] == last["frozen_identity"]
    assert set(first) == set(payload) == set(last)
    assert set(first["context"]) == set(last["context"])
    assert path.stat().st_size <= second_path.stat().st_size + 512
    for name, value in parent.named_buffers():
        assert torch.equal(value, third.model.state_dict()[name])


@pytest.mark.parametrize("problem", ["missing_root", "wrong_report", "wrong_root_data", "wrong_config"])
def test_inherited_save_requires_authenticated_original_root(tmp_path, saved, case, problem):  # noqa: F811
    first, _ = saved
    parent = validate(first)
    evidence = inherited_field_evidence(first)
    arrays = deepcopy(case[3])
    arrays["coarse_fields"][:28] += .1
    result = fit_field_candidate(parent, evidence, arrays, epochs=1, batch_size=8, candidate_id="second")
    root = deepcopy(first["root_fit"])
    if problem == "missing_root":
        root = None
    elif problem == "wrong_report":
        root["fit_report"]["n_snapshots"] += 1
    elif problem == "wrong_root_data":
        root["training_evidence"]["dataset_fingerprint"]["training_sha256"] = "0" * 64
    else:
        root["config"]["hidden_dims"] = [8]
    destination = tmp_path / "protected.pt"
    destination.write_bytes(b"existing artifact")
    with pytest.raises(ValueError):
        save_field_candidate_snapshot(destination, result, parent, evidence, first["root_fit"]["fit_report"], arrays,
            node_id="surrogate", execution_fingerprint="b" * 64, root_fit=root)
    assert destination.read_bytes() == b"existing artifact"


@pytest.mark.parametrize("problem", ["policy", "evaluation", "identity", "extra", "schema"])
def test_inherited_source_policy_is_not_ordinary_fitting(saved, problem):
    first, _ = saved
    evidence = inherited_field_evidence(first)
    config = first["root_fit"]["config"]
    validate_field_source_evidence(evidence, config)
    with pytest.raises(ValueError):
        validate_field_training_evidence(evidence, config, stride=1)
    if problem == "policy":
        evidence["normalization_policy"] = "all_training_rows_sample_std_clamped_1e-6"
    elif problem == "evaluation":
        evidence["evaluation_mode"] = "continuous_test_zero_initial_state"
    elif problem == "identity":
        evidence["frozen_fit_identity"] = "invalid"
    elif problem == "extra":
        evidence["parent"] = deepcopy(evidence)
    else:
        evidence["schema"] = "condition-field-training-v1"
    with pytest.raises(ValueError):
        validate_field_source_evidence(evidence, config)
