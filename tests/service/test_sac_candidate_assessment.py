"""Tiny deterministic ONNX models; no optimizer or training."""

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from dsnnml.service.sac_candidate_assessment import compare_sac_models


def actor(scale):
    graph = helper.make_graph([helper.make_node("Mul", ["state", "scale"], ["action"])], "actor",
        [helper.make_tensor_value_info("state", TensorProto.FLOAT, [None, 1])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [None, 1])],
        [numpy_helper.from_array(np.array([scale], dtype=np.float32), "scale")])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8).SerializeToString()


def environments():
    return {name: dict(A=np.array([[.5]], dtype=np.float32), B=np.array([[.2]], dtype=np.float32),
        test_initial_states=np.array([[value]], dtype=np.float32))
        for name, value in (("parent_test", .4), ("candidate_test", .7))}


def test_identical_actors_have_zero_deltas_and_fixed_budget():
    points = []
    report = compare_sac_models(actor(0), actor(0), environments(), 4, check=points.append)
    assert points.count("sac_paired_assessment_step") == 16
    for item in report["cohorts"].values():
        assert item["parent"] == item["candidate"]
        assert item["delta_candidate_minus_parent"] == dict(mean_return=0., safety_stops=0)
    assert report["parent_model_sha256"] == report["candidate_model_sha256"]
    assert report["decision"] == "not_evaluated" and not report["production_approved"]


def test_known_scalar_return_and_difference():
    report = compare_sac_models(actor(0), actor(.5), environments(), 1)
    for name, initial in (("parent_test", .4), ("candidate_test", .7)):
        item = report["cohorts"][name]
        assert item["parent"]["mean_return"] == pytest.approx(-initial ** 2)
        assert item["candidate"]["mean_return"] == pytest.approx(-initial ** 2 * 1.0125)
        assert item["delta_candidate_minus_parent"]["mean_return"] < 0


def test_training_arrays_ignored_and_safety_stops_reported():
    data = environments()
    baseline = compare_sac_models(actor(0), actor(.5), data, 2)
    for item in data.values():
        item["train_initial_states"] = np.array([[np.nan]], dtype=np.float32)
        item["validation_initial_states"] = np.array([[np.nan]], dtype=np.float32)
    assert compare_sac_models(actor(0), actor(.5), data, 2) == baseline
    for item in data.values():
        item["B"][:] = 100
    stopped = compare_sac_models(actor(0), actor(1), data, 2)
    for item in stopped["cohorts"].values():
        assert item["parent"]["safety_stops"] == 0
        assert item["candidate"]["safety_stops"] == 1
        assert item["delta_candidate_minus_parent"]["safety_stops"] == 1


@pytest.mark.parametrize("horizon", [True, 0, 257])
def test_invalid_budget_rejected(horizon):
    with pytest.raises(ValueError, match="budget"):
        compare_sac_models(actor(0), actor(0), environments(), horizon)


def test_invalid_action_and_cancellation_fail_closed():
    with pytest.raises(ValueError, match="action"):
        compare_sac_models(actor(0), actor(10), environments(), 2)
    def stop(point):
        if point == "sac_paired_assessment_step":
            raise RuntimeError("cancelled")
    with pytest.raises(RuntimeError, match="cancelled"):
        compare_sac_models(actor(0), actor(0), environments(), 2, check=stop)


@pytest.mark.parametrize("fault", ["none", "model", "environment", "changed_authority"])
def test_pinned_parent_and_recheck(tmp_path, monkeypatch, fault):
    import hashlib
    from types import SimpleNamespace

    from dsnnml.service.sac_candidate_assessment import assess_sac_candidate
    from dsnnml.training.sac_offline import load_control_environment
    from tests.service.test_sac_simulation import environment

    ref = environment(tmp_path / "parent.npz")
    data = load_control_environment(ref.local_path())
    model = actor(0)
    path = tmp_path / "model.onnx"
    path.write_bytes(model)
    hashes = dict(model=hashlib.sha256(model).hexdigest(), environment=ref.checksum[7:],
                  candidate_environment="c" * 64, control_semantics="d" * 64)
    spec = dict(parent_job_id="parent", parent_order_id="parent-order", observed_hashes=hashes)
    order = dict(recipe_snapshot=dict(nodes=[dict(parameters=dict(incremental=spec, horizon=2))]))
    parent = dict(order=dict(recipe_snapshot=dict(nodes=[dict(node_id="sac")]),
                            data_bindings={"sac.environment": ref.to_dict()}))
    repo = SimpleNamespace(get_run_with_order=lambda _: parent)
    observations = []
    def inspect(*args):
        observations.append(1)
        return dict(artifact_sha256=dict(model=hashes["model"]),
                    version=2 if fault == "changed_authority" and len(observations) > 1 else 1)
    monkeypatch.setattr("dsnnml.service.sac_candidate_assessment.inspect_sac_parent_files", inspect)
    monkeypatch.setattr("dsnnml.service.sac_candidate_assessment._stage_snapshot_location", lambda *a: (path, len(model), {}))
    if fault == "model":
        path.write_bytes(actor(.1))
    if fault == "environment":
        hashes["environment"] = "e" * 64
    if fault == "none":
        result = assess_sac_candidate(repo, tmp_path, order, data, model, check=lambda _: None)
        assert result["parent_job_id"] == "parent" and len(observations) == 2
    else:
        with pytest.raises(ValueError, match="changed"):
            assess_sac_candidate(repo, tmp_path, order, data, model, check=lambda _: None)
