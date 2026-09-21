"""Fixed physical diagnostics never replace full-field prediction errors."""

import copy
import hashlib

import numpy as np
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.gnn_candidate_assessment import compare_gnn_models
from dsnnml.training.fixed_field_physics import FixedFieldPhysics
from tests.service.test_gnn_candidate_assessment import model


@pytest.fixture
def scalar_pair(tmp_path):
    parameters = {"condition_variables": ["position", "angle"], "field_variables": ["deviation"],
                  "n_rings": 2, "n_sectors": 2, "n_vars": 1,
                  "train_ratio": .5, "val_ratio": .25, "test_ratio": .25, "split_seed": 42}
    fields = np.arange(48, dtype=np.float32).reshape(12, 4) / 10
    path = tmp_path / "fields.npz"
    np.savez_compressed(path, conditions=np.ones((12, 2), dtype=np.float32), fields=fields)
    ref = ArtifactRef.from_local_file("physical-field", path, kind="dataset", format="npz", metadata={
        "contract_id": "annulus-field-pairs-v1", "dataset_version": "synthetic-v1",
        "condition_variables": parameters["condition_variables"], "field_variables": parameters["field_variables"],
        "topology": {key: parameters[key] for key in ("n_rings", "n_sectors", "n_vars")},
    }).to_dict()
    pod = {"config": {"field_dim": 4, "n_modes": 2, "field_variables": ["deviation"]},
           "state_dict": {"field_mean": torch.zeros(4), "basis": torch.eye(4)[:, :2].clone(), "explained_var": torch.tensor([.5, .5])},
           "fit_report": {"field_dim": 4, "n_modes": 2, "n_snapshots": 6, "energy_captured": 1.,
                          "compress_ratio": .5, "singular_values": [1., 1.]}}
    rules = FixedFieldPhysics({"enabled": True, "equations": ["mass_conservation", "momentum_conservation"], "lambda_pde": .2},
                             n_rings=2, n_sectors=2, n_vars=1)
    return (model(tmp_path / "parent.onnx", 0, output_width=4), model(tmp_path / "child.onnx", 1, output_width=4),
            {"retention_data": copy.deepcopy(ref), "adaptation_data": copy.deepcopy(ref)}, parameters, pod, rules, fields)


def compare(pair, **kwargs):
    return compare_gnn_models(*pair[:4], parent_pod=pair[4], physics_contract=pair[5].manifest, **kwargs)


def test_diagnostics_match_direct_holdout_residuals_and_keep_prediction_metrics(scalar_pair):
    pair = scalar_pair
    rng = torch.get_rng_state().clone()
    report = compare(pair)
    plain = compare_gnn_models(*pair[:4], parent_pod=pair[4])
    assert report["schema_version"] == "1.1" and report["physics_contract"] == pair[5].manifest
    order = torch.randperm(12, generator=torch.Generator().manual_seed(42)).numpy()
    target = pair[5].loss(torch.from_numpy(pair[6][order[9:]].copy())).residuals
    child = pair[5].loss(torch.tensor([[1., 10., 1., 10.]] * 3)).residuals
    for role, details in report["datasets"].items():
        diagnosis = details.pop("physics_diagnostics")
        assert details == plain["datasets"][role]
        assert diagnosis["residuals"]["parent"] == {key: 0 for key in target}
        assert diagnosis["residuals"]["target"] == pytest.approx({key: float(value) for key, value in target.items()})
        assert diagnosis["residuals"]["candidate"] == pytest.approx({key: float(value) for key, value in child.items()})
        assert diagnosis["candidate_minus_parent"] == diagnosis["residuals"]["candidate"]
        assert not diagnosis["used_for_training_or_selection"] and not diagnosis["engineering_acceptance_assessed"]
    assert not report["auto_publish"] and not report["production_approved"]
    assert torch.equal(rng, torch.get_rng_state())


def test_diagnostics_use_sample_weighted_batches_and_ignore_nonholdout(scalar_pair, monkeypatch):
    from dsnnml.service import gnn_candidate_assessment as assessment

    baseline = compare(scalar_pair)
    monkeypatch.setattr(assessment, "MAX_BATCH_ELEMENTS", 8)  # Two samples plus a tail of one.
    paths = {role: ArtifactRef.from_value(ref).local_path() for role, ref in scalar_pair[2].items()}
    for path in set(paths.values()):
        with np.load(path) as archive:
            conditions, fields = archive["conditions"], archive["fields"]
        order = torch.randperm(12, generator=torch.Generator().manual_seed(42)).numpy()
        fields[order[:9]] += 100
        np.savez_compressed(path, conditions=conditions, fields=fields)
    # Both references name the same immutable test fixture; repin only after all edits.
    for role, ref in scalar_pair[2].items():
        ref["checksum"] = "sha256:" + hashlib.sha256(paths[role].read_bytes()).hexdigest()
    batched = compare(scalar_pair)
    for role, details in batched["datasets"].items():
        original = baseline["datasets"][role]["physics_diagnostics"]
        for name, values in details["physics_diagnostics"]["residuals"].items():
            assert values == pytest.approx(original["residuals"][name], rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("problem", ["operator", "weight", "variables", "missing"])
def test_inconsistent_physics_contract_rejected(scalar_pair, problem):
    manifest = scalar_pair[5].manifest
    if problem == "operator":
        manifest["operators"] = {}
    elif problem == "weight":
        manifest["lambda_pde"] = float("nan")
    elif problem == "variables":
        manifest["n_vars"] = 2
    else:
        manifest = {}
    with pytest.raises(ValueError):
        compare_gnn_models(*scalar_pair[:4], parent_pod=scalar_pair[4], physics_contract=manifest)


def test_physics_diagnostic_cancellation_does_not_write(scalar_pair, tmp_path):
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    def cancel(point):
        if point == "gnn_assessment_physics":
            raise RuntimeError("cancelled physics")
    with pytest.raises(RuntimeError, match="cancelled physics"):
        compare(scalar_pair, check=cancel)
    assert before == {path: path.read_bytes() for path in tmp_path.iterdir()}
