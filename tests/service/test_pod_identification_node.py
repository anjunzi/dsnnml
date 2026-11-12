"""Internal node delivery, three-transition CPU fit, no production admission."""

import json

import numpy as np
import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.domain.pod_identification_ports import identification_ports
from dsnnml.service import pod_identification_node as module
from dsnnml.service.node_runner import NodeExecutionContext, NodeRuntimeResources
from tests.service.test_pod_identification_execution import sources


def context(tmp_path):
    basis, training, evaluation = sources(tmp_path)
    workspace = tmp_path / "run"
    workspace.mkdir()
    return NodeExecutionContext(component="PODIdentification", node_id="identify", stage_id="fit",
        inputs={name: ArtifactRef.from_value(ref) for name, ref in
                (("basis", basis), ("training_0", training[0]), ("evaluation_0", evaluation[0]))},
        payload={"parameters": {"sample_period_seconds": .25}}, execution_fingerprint="fixed",
        runtime=NodeRuntimeResources.from_local_workspace("run-1", workspace))


def test_node_complete_delivery_and_no_overwrite(tmp_path):
    ctx = context(tmp_path)
    result = module.execute_pod_identification(ctx)
    result.output_artifacts["identification"].local_path()
    card = json.loads((tmp_path / "run/pod_identification/card.json").read_text(encoding="utf-8"))
    assert card["training"]["training_performed"]
    assert not card["training"]["optimizer_used"]
    assert not card["training"]["basis_fitted"]
    assert result.metrics["max_output_relative_l2"] < 1e-12
    assert card["evaluation"]["aggregation"] == "maximum_over_evaluation_trajectories"
    assert "checkpoint" not in result.artifacts
    with pytest.raises(ValueError, match="不覆盖"):
        module.execute_pod_identification(ctx)


@pytest.mark.parametrize("point", ["before", "after_fit", "publish"])
def test_cancel_does_not_publish(tmp_path, monkeypatch, point):
    ctx = context(tmp_path)
    ctx.cancellation_token = CancellationToken()
    if point == "before":
        ctx.cancellation_token.request("test")
    else:
        original = ctx.cancellation_token.raise_if_requested

        def cancel(safe_point):
            if (point == "after_fit" and safe_point.endswith("after_fit")
                    or point == "publish" and safe_point.endswith("before_publish")):
                ctx.cancellation_token.request("test")
            original(safe_point)

        monkeypatch.setattr(ctx.cancellation_token, "raise_if_requested", cancel)
    with pytest.raises(CancellationRequested):
        module.execute_pod_identification(ctx)
    assert list((tmp_path / "run").iterdir()) == []


def test_bad_source_no_partial_delivery(tmp_path):
    ctx = context(tmp_path)
    (tmp_path / "evaluation.npz").write_bytes(b"changed")
    with pytest.raises(ValueError):
        module.execute_pod_identification(ctx)
    assert list((tmp_path / "run").iterdir()) == []


@pytest.mark.parametrize("ports", [[], ["basis", "training_1", "evaluation_0"],
    ["basis", "training_0", "evaluation_0", "unknown"], ["basis", "training_0", "training_0", "evaluation_0"]])
def test_port_contract_rejects_ambiguity(ports):
    with pytest.raises(ValueError):
        identification_ports(ports)


def test_ports_use_numeric_not_lexicographic_order():
    groups = identification_ports(["basis", "evaluation_0"] + ["training_" + str(index) for index in reversed(range(12))])
    assert groups["training"][2] == "training_2"
    assert groups["training"][-1] == "training_11"


def test_multiple_evaluations_report_worst_coordinate_error(tmp_path):
    ctx = context(tmp_path)
    with np.load(tmp_path / "evaluation.npz", allow_pickle=False) as source:
        arrays = {name: source[name].copy() for name in source.files}
    arrays["outputs"] += 10
    path = tmp_path / "evaluation-other.npz"
    np.savez(path, **arrays)
    metadata = dict(ctx.inputs["evaluation_0"].metadata)
    metadata["group_id"] = "another-heldout-experiment"
    ctx.inputs["evaluation_1"] = ArtifactRef.from_local_file("another-evaluation", path, kind="dataset", format="npz",
                                                             metadata=metadata)
    result = module.execute_pod_identification(ctx)
    card = json.loads((tmp_path / "run/pod_identification/card.json").read_text(encoding="utf-8"))
    assert result.metrics["evaluation_trajectory_count"] == 2
    assert card["evaluation"]["per_variable"]["outputs/y"]["rmse"] == pytest.approx(10)
    assert card["evaluation"]["per_variable"]["outputs/y"]["max_error"] == pytest.approx(10)
