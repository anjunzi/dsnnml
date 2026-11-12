"""Numerical snapshot checks are not a substitute for controlled parent reads."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from dsnnml.service.temporal_snapshot import validate_temporal_snapshot
from dsnnml.training.temporal_field_artifact import save_temporal_field
from dsnnml.training.temporal_field_data import load_temporal_field
from dsnnml.training.temporal_field_training import basis_identity, fit_temporal_field

FP = "a" * 64


@pytest.fixture(scope="module")
def valid_payload(tmp_path_factory):
    root = tmp_path_factory.mktemp("temporal-snapshot")
    times = np.arange(40, dtype=np.float64) * 0.1
    fields = np.stack([np.sin(times), np.cos(times), times * 0.1], axis=1)[:, :, None].astype(np.float32)
    np.savez(root / "data.npz", times=times, snapshots=fields)
    data = load_temporal_field(root / "data.npz", field_variables=["pressure"],
                               point_ids=["a", "b", "c"], sequence_length=3)
    fit = fit_temporal_field(data, n_modes=2, hidden_dims=[4], epochs=1)
    save_temporal_field(fit, root / "model.pt", node_id="lstm", execution_fingerprint=FP, data=data)
    return torch.load(root / "model.pt", map_location="cpu", weights_only=True)


def validate(payload, **kwargs):
    return validate_temporal_snapshot(payload, node_id="lstm", execution_fingerprint=FP, **kwargs)


@pytest.mark.parametrize("problem", [None, "digest", "architecture", "rank", "partial"])
def test_derived_definitions_bound_to_actual_snapshot(valid_payload, problem):
    from dsnnml.domain.algorithm_definition import validate_algorithm_definition
    from dsnnml.domain.lstm_architecture import validate_lstm_definition
    from dsnnml.domain.temporal_design import model_temporal_definitions
    from tests.service.test_temporal_design_plan import recipe

    payload = deepcopy(valid_payload)
    definitions = {n["component"]: n["parameters"]["component_definition"]
                   for n in recipe()["nodes"] if "component_definition" in n["parameters"]}
    lstm = definitions["LSTMBlackbox"]
    lstm["architecture"].update(hidden_dims=[4], dropout=payload["dropout"])
    lstm.pop("definition_sha256")
    definitions["LSTMBlackbox"] = validate_lstm_definition(lstm, require_digest=False)
    if problem == "digest":
        definitions["LSTMBlackbox"]["definition_sha256"] = "0" * 64
    elif problem == "architecture":
        lstm["architecture"]["hidden_dims"] = [8]
        definitions["LSTMBlackbox"] = validate_lstm_definition(lstm, require_digest=False)
    elif problem == "rank":
        pod = definitions["PODReducer"]
        pod["configuration"]["n_modes"] = 1
        pod.pop("definition_sha256")
        definitions["PODReducer"] = validate_algorithm_definition(pod, require_digest=False)
    elif problem == "partial":
        del definitions["LSTMBlackbox"]
    payload["component_definitions"] = definitions
    if problem:
        with pytest.raises(ValueError):
            validate(payload)
    else:
        assert model_temporal_definitions(validate(payload).model) == definitions


def test_restores_fresh_cpu_model_without_rng_or_payload_mutation(valid_payload):
    before = torch.get_rng_state().clone()
    original = deepcopy(valid_payload)
    fit = validate(valid_payload)
    assert torch.equal(before, torch.get_rng_state())
    assert not fit.model.training
    for key, value in fit.model.state_dict().items():
        assert value.device.type == "cpu"
        assert value.data_ptr() != valid_payload["state_dict"][key].data_ptr()
        torch.testing.assert_close(value, original["state_dict"][key], rtol=0, atol=0)
    assert torch.isfinite(fit.model(torch.zeros(2, 9))).all()


@pytest.mark.parametrize("mutation", [
    "extra", "missing", "joint", "source", "node", "fingerprint", "axis", "basis",
    "normalization", "zero_scale", "nan", "sparse", "meta", "double", "report",
    "energy", "singular", "rank_samples", "best_epoch", "shape", "tensor_key", "sample_count",
    "old_schema", "missing_evidence", "source_evidence", "split_digest", "training_digest", "window",
])
def test_rejects_invalid_snapshot(valid_payload, mutation):
    payload = deepcopy(valid_payload)
    state = payload["state_dict"]
    if mutation == "extra":
        payload["optimizer"] = {}
    elif mutation == "missing":
        del payload["history"]
    elif mutation == "joint":
        payload["schema"] = "joint-temporal-final-v1"
    elif mutation == "source":
        payload["source_identity"] = ""
    elif mutation == "node":
        payload["node_id"] = "other"
    elif mutation == "fingerprint":
        payload["execution_fingerprint"] = "b" * 64
    elif mutation == "axis":
        payload["point_ids"].reverse()
    elif mutation == "basis":
        state["pod.basis"].add_(1)
    elif mutation == "normalization":
        state["network.input_mean"].add_(1)
    elif mutation == "zero_scale":
        state["network.input_std"].zero_()
    elif mutation == "nan":
        state["pod.field_mean"][0] = float("nan")
    elif mutation in {"sparse", "meta", "double"}:
        value = state["pod.basis"]
        state["pod.basis"] = value.to_sparse() if mutation == "sparse" else value.to(
            "meta" if mutation == "meta" else torch.float64)
    elif mutation == "report":
        payload["pod_report"]["extra"] = 1
    elif mutation == "energy":
        payload["pod_report"]["energy_captured"] = 0.0
    elif mutation == "singular":
        payload["pod_report"]["singular_values"][0] = -1.0
    elif mutation == "rank_samples":
        payload["pod_report"]["n_snapshots"] = 2
    elif mutation == "sample_count":
        payload["pod_report"]["n_snapshots"] += 1
    elif mutation == "old_schema":
        payload["schema"] = "same-grid-temporal-final-v1"
    elif mutation == "missing_evidence":
        del payload["training_evidence"]
    elif mutation == "source_evidence":
        payload["training_evidence"]["source_identity"] = "b" * 64
    elif mutation in {"split_digest", "training_digest"}:
        payload["training_evidence"]["dataset_fingerprint"][
            "split_sha256" if mutation == "split_digest" else "training_sha256"] = "bad"
    elif mutation == "window":
        payload["training_evidence"]["window_plans"]["train"]["stride"] = 2
    elif mutation == "best_epoch":
        payload["best_epoch"] = 2
    elif mutation == "shape":
        state["pod.field_mean"] = torch.zeros(4)
    else:
        state["unknown"] = torch.zeros(1)
    before = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        validate(payload)
    assert torch.equal(before, torch.get_rng_state())


def test_rehashed_nonorthonormal_basis_still_rejected(valid_payload):
    payload = deepcopy(valid_payload)
    fit = validate(payload)
    fit.model.pod.basis.mul_(2)
    payload["state_dict"]["pod.basis"] = fit.model.pod.basis.clone()
    payload["basis_identity"] = basis_identity(fit.model.pod, field_variables=fit.field_variables,
                                                point_ids=fit.point_ids)
    with pytest.raises(ValueError, match="orthonormal"):
        validate(payload)


def test_budget_checked_before_model_construction(valid_payload, monkeypatch):
    import dsnnml.service.temporal_snapshot as module

    monkeypatch.setattr(module, "MAX_MODEL_ELEMENTS", 1)
    monkeypatch.setattr(module, "_restore", lambda *args, **kwargs: pytest.fail("constructed model"))
    with pytest.raises(ValueError, match="budget"):
        validate(valid_payload)


def test_cancellation_does_not_mutate_rng(valid_payload):
    before = torch.get_rng_state().clone()

    def cancel():
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        validate(valid_payload, check=cancel)
    assert torch.equal(before, torch.get_rng_state())
