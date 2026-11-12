"""Minimum CPU evidence tests; candidate admission/training remains closed."""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import onnx  # noqa: F401 -- preserve the known Windows Python 3.8 native import order
import pytest
import torch

from dsnnml.service.joint_snapshot import validate_joint_snapshot
from dsnnml.training.joint_candidate_identity import (
    joint_training_evidence,
    validate_joint_candidate_data,
    validate_joint_training_evidence,
)
from dsnnml.training.joint_temporal import fit_joint_temporal
from dsnnml.training.temporal_candidate_identity import temporal_candidate_fingerprint
from dsnnml.training.temporal_field_artifact import _restore, save_temporal_field
from dsnnml.training.temporal_field_training import basis_identity
from tests.service.test_joint_temporal import parameters
from tests.training.test_temporal_field_training import dataset

FP = "a" * 64


@pytest.fixture(scope="module")
def joint_case(tmp_path_factory):
    root = tmp_path_factory.mktemp("joint-snapshot")
    data = dataset(root)
    fit = fit_joint_temporal(data, parameters())
    save_temporal_field(fit, root / "joint.pt", node_id="joint", execution_fingerprint=FP, data=data)
    payload = torch.load(root / "joint.pt", map_location="cpu", weights_only=True)
    return data, fit, payload


def validate(payload):
    return validate_joint_snapshot(payload, node_id="joint", execution_fingerprint=FP)


def test_joint_snapshot_records_actual_data_and_restores_independent_model(joint_case, monkeypatch):
    data, fit, payload = joint_case
    monkeypatch.setattr(type(fit.model.pod), "fit", lambda *a, **k: pytest.fail("must not refit POD"))
    monkeypatch.setattr(torch.optim.Adam, "__init__", lambda *a, **k: pytest.fail("must not construct optimizer"))
    rng = torch.get_rng_state().clone()
    restored = validate(payload)
    assert payload["training_evidence"] == joint_training_evidence(data)
    assert torch.equal(rng, torch.get_rng_state())
    for key, value in restored.model.state_dict().items():
        assert value.data_ptr() != payload["state_dict"][key].data_ptr()
        torch.testing.assert_close(value, fit.model.state_dict()[key], rtol=0, atol=0)
    x = torch.from_numpy(np.array(data.flat_fields[:3], copy=True)).reshape(1, -1)
    torch.testing.assert_close(restored.model(x), fit.model(x), rtol=0, atol=0)


@pytest.mark.parametrize("fault", ["missing_evidence", "ordinary_evidence", "source", "window", "split_digest",
    "training_digest", "extra", "schema", "decoder_missing", "decoder_shape", "decoder_nan", "dtype",
    "sparse", "meta", "field_scale", "coefficient_scale", "asymmetric_scale", "pod", "report_samples",
    "objective", "optimizer", "updates", "best_epoch", "hidden", "epoch_budget", "node"])
def test_strict_joint_snapshot_rejects_unproven_or_inconsistent_parent(joint_case, fault):
    data, _, original = joint_case
    payload = deepcopy(original)
    state = payload["state_dict"]
    if fault == "missing_evidence":
        del payload["training_evidence"]
        # Existing inference artifacts are not destroyed or automatically promoted.
        assert _restore(payload, node_id="joint", execution_fingerprint=FP).model.decoder_hidden == 4
    elif fault == "ordinary_evidence":
        from dsnnml.training.temporal_candidate_identity import temporal_training_evidence

        payload["training_evidence"] = temporal_training_evidence(data)
    elif fault == "source":
        payload["training_evidence"]["source_identity"] = "b" * 64
    elif fault == "window":
        payload["training_evidence"]["window_plans"]["train"]["stride"] = 2
    elif fault in {"split_digest", "training_digest"}:
        key = "split_sha256" if fault == "split_digest" else "training_sha256"
        payload["training_evidence"]["dataset_fingerprint"][key] = "broken"
    elif fault == "extra":
        payload["optimizer_state_dict"] = {}
    elif fault == "schema":
        payload["schema"] = "same-grid-temporal-final-v2"
    elif fault == "decoder_missing":
        del state["residual_decoder.2.bias"]
    elif fault == "decoder_shape":
        state["residual_decoder.0.weight"] = torch.zeros(1, 1)
    elif fault == "decoder_nan":
        state["residual_decoder.2.bias"][0] = float("nan")
    elif fault in {"dtype", "sparse", "meta"}:
        value = state["residual_decoder.0.weight"]
        state["residual_decoder.0.weight"] = value.double() if fault == "dtype" else value.to_sparse() if fault == "sparse" else value.to("meta")
    elif fault == "field_scale":
        state["field_scale"][0] = 1e-9
    elif fault == "coefficient_scale":
        state["network.input_std"].fill_(1e-9)
        state["network.output_std"].fill_(1e-9)
    elif fault == "asymmetric_scale":
        state["network.input_std"].add_(1)
    elif fault == "pod":
        state["pod.basis"].mul_(2)
        pod = deepcopy(joint_case[1].model.pod)
        pod.load_state_dict({key[4:]: value for key, value in state.items() if key.startswith("pod.")})
        payload["basis_identity"] = basis_identity(pod, field_variables=joint_case[1].field_variables,
            point_ids=joint_case[1].point_ids)
    elif fault == "report_samples":
        payload["pod_report"]["n_snapshots"] += 1
    elif fault in {"objective", "optimizer", "updates"}:
        report = payload["pod_report"]["joint"]
        if fault == "objective":
            report["loss"] = "coefficient_mse"
        elif fault == "optimizer":
            report["optimizer"] = "Adam_network_only"
        else:
            report["parameter_update_l2"]["residual_decoder"] = float("nan")
    elif fault == "best_epoch":
        payload["best_epoch"] = 0
    elif fault == "hidden":
        payload["hidden_dims"] = [257]
    elif fault == "epoch_budget":
        payload["history"] *= 257
    else:
        payload["node_id"] = "foreign"
    with pytest.raises(ValueError):
        validate(payload)


@pytest.mark.parametrize("fault", ["unchanged", "timestamps_only", "holdout_only", "validation_only",
    "point_order", "variables", "interval", "sequence", "stride", "batch", "pod", "scale"])
def test_joint_new_training_observations_and_frozen_contract(joint_case, fault):
    data, _, payload = joint_case
    parent = validate(payload)
    fields = np.array(data.snapshots, copy=True)
    if fault not in {"unchanged", "timestamps_only", "holdout_only", "validation_only"}:
        fields[:5] += .01
    if fault in {"holdout_only", "validation_only"}:
        plan = data.plans["test" if fault == "holdout_only" else "validation"]
        fields[plan.start:plan.stop] += .01
    changed = replace(data, snapshots=fields)
    batch = 2
    if fault == "timestamps_only":
        changed = replace(changed, times=data.times + 10)
    elif fault == "interval":
        changed = replace(changed, times=data.times * 2)
    elif fault == "point_order":
        changed = replace(changed, point_ids=tuple(reversed(data.point_ids)))
    elif fault == "variables":
        changed = replace(changed, field_variables=("temperature",))
    elif fault in {"sequence", "stride"}:
        changed = replace(changed, plans={name: replace(plan, **{
            "sequence_length" if fault == "sequence" else "stride": 2}) for name, plan in data.plans.items()})
    elif fault == "batch":
        batch = True
    elif fault == "pod":
        parent.model.pod.basis.add_(1)
    elif fault == "scale":
        parent.model.field_scale.zero_()
    with pytest.raises(ValueError):
        validate_joint_candidate_data(parent, payload["training_evidence"], changed, batch)


def test_joint_candidate_data_check_is_readonly_and_does_not_fit(joint_case, monkeypatch):
    data, _, payload = joint_case
    parent = validate(payload)
    monkeypatch.setattr(type(parent.model.pod), "fit", lambda *a, **k: pytest.fail("POD refit"))
    fields = np.array(data.snapshots, copy=True)
    fields[:5] += .01
    fields.flags.writeable = False
    changed = replace(data, snapshots=fields)
    before = deepcopy(parent.model.state_dict())
    rng = torch.get_rng_state().clone()
    identity = validate_joint_candidate_data(parent, payload["training_evidence"], changed, 2)
    assert identity == temporal_candidate_fingerprint(changed)
    assert torch.equal(rng, torch.get_rng_state())
    for key, value in parent.model.state_dict().items():
        assert torch.equal(value, before[key])
    assert not changed.snapshots.flags.writeable


def test_missing_or_mismatched_data_cannot_publish_new_joint_evidence(joint_case, tmp_path):
    data, fit, _ = joint_case
    target = tmp_path / "joint.pt"
    for actual in (None, replace(data, times=data.times + 1)):
        with pytest.raises(ValueError):
            save_temporal_field(fit, target, node_id="joint", execution_fingerprint=FP, data=actual)
        assert not target.exists()


def test_evidence_recording_does_not_reduce_ordinary_joint_window_budget():
    from dsnnml.training.temporal_field_data import TemporalFieldDataset
    from dsnnml.training.temporal_windows import plan_temporal_splits

    # Pure hashing of <2 MiB, no model construction or training/pressure probe.
    times = np.arange(150_000, dtype=np.float64)
    data = TemporalFieldDataset(times, np.zeros((len(times), 1, 1), dtype=np.float32), ("p",), ("a",),
        plan_temporal_splits(times, sequence_length=3))
    evidence = joint_training_evidence(data)
    validate_joint_training_evidence(evidence, source_identity=evidence["source_identity"], sequence_length=3)
    with pytest.raises(ValueError, match="window budget"):
        temporal_candidate_fingerprint(data)  # The existing candidate limit is unchanged.


@pytest.mark.parametrize("limit", [True, 0, -1, 2**32])
def test_shared_identity_window_budget_cannot_be_unbounded(joint_case, limit):
    with pytest.raises(ValueError, match="window budget"):
        temporal_candidate_fingerprint(joint_case[0], max_windows=limit)
