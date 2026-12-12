import copy
import hashlib

import numpy as np
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.export.torchscript import torchscript_export
from dsnnml.service.gnn_candidate_assessment import compare_gnn_models

PARAMETERS = {"condition_variables": ["position", "angle"], "field_variables": ["pressure", "temperature"],
              "n_rings": 2, "n_sectors": 2, "n_vars": 2,
              "train_ratio": .5, "val_ratio": .25, "test_ratio": .25, "split_seed": 42}


def artifact(path, target):
    values = np.tile(np.array([target, target * 10], dtype=np.float32), (12, 4))
    np.savez_compressed(path, conditions=np.ones((12, 2), dtype=np.float32), fields=values)
    return ArtifactRef.from_local_file(path.stem, path, kind="dataset", format="npz", metadata={
        "contract_id": "annulus-field-pairs-v1", "dataset_version": path.stem,
        "condition_variables": PARAMETERS["condition_variables"], "field_variables": PARAMETERS["field_variables"],
        "topology": {key: PARAMETERS[key] for key in ("n_rings", "n_sectors", "n_vars")},
    }).to_dict()


def model(path, target, *, input_width=2, output_width=8, dynamic=True, dtype=torch.float32):
    layer = torch.nn.Linear(input_width, output_width).to(dtype).eval()
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.copy_(torch.tensor([target * (1 if index % 2 == 0 else 10) for index in range(output_width)]))
    torchscript_export(layer, torch.zeros(1, input_width, dtype=dtype), str(path), input_names=["conditions"], output_names=["fields"],
                      dynamic_axes={"conditions": {0: "batch"}, "fields": {0: "batch"}} if dynamic else None)
    return path.read_bytes()


@pytest.fixture
def pair(tmp_path):
    pod = {"config": {"field_dim": 8, "n_modes": 2, "field_variables": PARAMETERS["field_variables"]},
           "state_dict": {"field_mean": torch.zeros(8), "basis": torch.eye(8)[:, :2].clone(), "explained_var": torch.tensor([.5, .5])},
           "fit_report": {"field_dim": 8, "n_modes": 2, "n_snapshots": 6, "energy_captured": 1.,
                          "compress_ratio": .25, "singular_values": [1., 1.]}}
    spec = {"retention_data": artifact(tmp_path / "old.npz", 0), "adaptation_data": artifact(tmp_path / "new.npz", 1)}
    return model(tmp_path / "parent.onnx", 0), model(tmp_path / "child.onnx", 1), spec, pod


def compare(pair, **kwargs):
    return compare_gnn_models(*pair[:3], PARAMETERS, parent_pod=pair[3], **kwargs)


def test_paired_field_metrics_and_projection_do_not_confuse_nodes_with_samples(pair):
    report = compare(pair)
    old, new = (report["datasets"][key] for key in ("retention_data", "adaptation_data"))
    for variable, scale in (("pressure", 1), ("temperature", 10)):
        assert old["comparison"][variable]["rmse_increase"] == scale
        assert old["comparison"][variable]["relative_rmse_increase"] is None
        assert old["comparison"][variable]["observed_regression"]
        assert new["comparison"][variable]["rmse_gain"] == scale
        assert new["parent_pod_projection_metrics"][variable]["rmse"] == pytest.approx(scale * np.sqrt(.75))
    assert old["sample_count"] == 3 and old["node_count"] == 4 and old["metric_row_count"] == 12
    assert new["relative_l2"]["parent_pod_projection"] == pytest.approx(np.sqrt(.75))
    assert new["relative_l2"]["parent"] == 1 and new["relative_l2"]["candidate"] == 0
    for key in ("used_for_training_or_selection", "source_independence_verified", "production_approved", "auto_publish"):
        assert report[key] is False
    assert report["model_sha256"]["parent"] == hashlib.sha256(pair[0]).hexdigest()


def test_same_model_zero_difference_and_no_pod_mutation(pair):
    before = copy.deepcopy(pair[3])
    rng = torch.get_rng_state().clone()
    report = compare_gnn_models(pair[0], pair[0], pair[2], PARAMETERS, parent_pod=pair[3])
    for data in report["datasets"].values():
        assert all(item["rmse_increase"] == 0 and not item["observed_regression"] for item in data["comparison"].values())
    assert all(torch.equal(v, before["state_dict"][k]) for k, v in pair[3]["state_dict"].items())
    assert torch.equal(rng, torch.get_rng_state())


def test_training_validation_changes_do_not_influence_fixed_holdout(pair):
    before = compare(pair)
    order = torch.randperm(12, generator=torch.Generator().manual_seed(42)).numpy()
    for ref in pair[2].values():
        path = ArtifactRef.from_value(ref).local_path()
        with np.load(path) as archive:
            values = {key: archive[key] for key in archive.files}
        values["conditions"][order[:9]] += 100
        values["fields"][order[:9]] -= 1000
        np.savez_compressed(path, **values)
        ref["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    after = compare(pair)
    for role, original in before["datasets"].items():
        for key in ("parent_metrics", "candidate_metrics", "parent_pod_projection_metrics", "relative_l2", "comparison"):
            assert original[key] == after["datasets"][role][key]
        assert original["dataset_fingerprint"] != after["datasets"][role]["dataset_fingerprint"]


@pytest.mark.parametrize("problem", ["missing_pod", "pod_variables", "pod_nan", "pod_nonorthogonal", "pod_energy",
                                    "metadata", "checksum", "topology", "empty_model", "input_width", "output_width",
                                    "static", "double", "nonfinite"])
def test_bad_pod_dataset_or_model_rejected(pair, tmp_path, problem):
    parent, child, spec, pod = pair
    if problem == "missing_pod":
        pod = None
    elif problem == "pod_variables":
        pod["config"]["field_variables"] = ["temperature", "pressure"]
    elif problem == "pod_nan":
        pod["state_dict"]["field_mean"][0] = float("nan")
    elif problem == "pod_nonorthogonal":
        pod["state_dict"]["basis"] *= 2
    elif problem == "pod_energy":
        pod["fit_report"]["energy_captured"] = .5
    elif problem == "metadata":
        spec["retention_data"]["metadata"].pop("dataset_version")
    elif problem == "checksum":
        spec["retention_data"]["checksum"] = "sha256:" + "0" * 64
    elif problem == "topology":
        spec["retention_data"]["metadata"]["topology"] = {"n_rings": 1, "n_sectors": 4, "n_vars": 2}
    elif problem == "empty_model":
        child = b""
    else:
        options = {"input_width": {"input_width": 3}, "output_width": {"output_width": 2},
                   "static": {"dynamic": False}, "double": {"dtype": torch.float64}, "nonfinite": {}}[problem]
        child = model(tmp_path / "bad.onnx", float("nan") if problem == "nonfinite" else 1, **options)
    with pytest.raises(ValueError):
        compare_gnn_models(parent, child, spec, PARAMETERS, parent_pod=pod)


@pytest.mark.parametrize("point", ["gnn_assessment_models", "gnn_assessment_batch", "gnn_assessment_model",
                                 "gnn_assessment_projection", "gnn_assessment_complete"])
def test_cancellation_does_not_write_outputs(pair, tmp_path, point):
    before = {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    def check(value):
        if value == point:
            raise RuntimeError("canceled")
    with pytest.raises(RuntimeError, match="canceled"):
        compare(pair, check=check)
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}


def test_batch_budget_is_applied_to_fields_not_only_condition_width(pair, monkeypatch):
    from dsnnml.service import gnn_candidate_assessment as assessment

    # Force one full field per batch: using condition width alone would permit four.
    calls = []
    original = compare(pair)
    monkeypatch.setattr(assessment, "MAX_BATCH_ELEMENTS", 8)
    report = compare(pair, check=lambda point: calls.append(point))
    assert calls.count("gnn_assessment_batch") == 6
    # Float64 reduction order may differ by a few ulps (observed MAPE delta 2e-16).
    for role, details in report["datasets"].items():
        for key in ("parent_metrics", "candidate_metrics", "parent_pod_projection_metrics"):
            actual = details.pop(key)
            expected = original["datasets"][role].pop(key)
            for variable in PARAMETERS["field_variables"]:
                assert actual[variable] == pytest.approx(expected[variable], rel=1e-12, abs=1e-12)
    assert report == original
    assert report["datasets"]["retention_data"]["metric_row_count"] == 12
