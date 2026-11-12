"""Direct node contract, tiny CPU algebra, no public production admission yet."""

import json

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.node_runner import NodeExecutionContext, NodeRuntimeResources
from dsnnml.service.pod_projection_node import execute_pod_projection
from tests.service.test_pod_projection_build import sources
from tests.service.test_pod_projection_execution import inputs


def context(tmp_path):
    source, basis = sources(tmp_path)
    _, trajectory = inputs(tmp_path)
    workspace = tmp_path / "run"
    workspace.mkdir()
    return NodeExecutionContext(component="PODProjection", node_id="projection", stage_id="stage-1",
        inputs={name: ArtifactRef.from_value(ref) for name, ref in
                (("source", source), ("basis", basis), ("trajectory", trajectory))},
        payload={"parameters": {"sample_period_seconds": .25}}, execution_fingerprint="example",
        runtime=NodeRuntimeResources.from_local_workspace("run-1", workspace))


def test_node_delivers_verified_bundle_card_and_nonmixed_metrics(tmp_path):
    ctx = context(tmp_path)
    result = execute_pod_projection(ctx)
    result.output_artifacts["projection"].local_path()
    card = json.loads((tmp_path / "run/pod_projection/card.json").read_text(encoding="utf-8"))
    assert card["training"]["training_performed"] is False
    assert "rmse" not in card["evaluation"]["summary"]
    assert card["evaluation"]["per_variable"]["states/temperature_1"]["rmse"] > 1
    assert card["evaluation"]["per_variable"]["outputs/sensor"]["rmse"] < 1e-12
    assert result.outputs["stage_state"]["execution_fingerprint"] == "example"
    assert "checkpoint" not in result.artifacts
    from dsnnml.service.acceptance import evaluate_acceptance, variable_units_from_bindings

    rules = [{"criterion_id": "all-output", "metric": "max_output_relative_l2", "operator": "lte",
              "threshold": 1e-12, "scope": "end_to_end", "unit": "1", "required": True},
             {"criterion_id": "state-loss", "metric": "rmse", "operator": "lte", "threshold": .1,
              "scope": "output.states/temperature_1", "unit": "K", "required": True}]
    verdict = evaluate_acceptance(rules, result.metrics, card=card,
        variable_units=variable_units_from_bindings({key: ref.to_dict() for key, ref in ctx.inputs.items()}))
    assert verdict["status"] == "failed"
    with pytest.raises(ValueError, match="不覆盖"):
        execute_pod_projection(ctx)


def test_bad_trajectory_does_not_publish_partial_artifacts(tmp_path):
    ctx = context(tmp_path)
    (tmp_path / "trajectory.npz").write_bytes(b"changed")
    with pytest.raises(ValueError):
        execute_pod_projection(ctx)
    assert list((tmp_path / "run").iterdir()) == []


def test_cancelled_node_does_not_build_or_publish(tmp_path):
    ctx = context(tmp_path)
    ctx.cancellation_token = CancellationToken()
    ctx.cancellation_token.request("test")
    with pytest.raises(CancellationRequested):
        execute_pod_projection(ctx)
    assert list((tmp_path / "run").iterdir()) == []


def test_cancel_after_evaluation_cleans_stage_without_publication(tmp_path, monkeypatch):
    from dsnnml.service import pod_projection_node as module

    ctx = context(tmp_path)
    ctx.cancellation_token = CancellationToken()
    evaluate = module.evaluate_pod_projection

    def cancel_after(*args, **kwargs):
        report = evaluate(*args, **kwargs)
        ctx.cancellation_token.request("after evaluation")
        return report

    monkeypatch.setattr(module, "evaluate_pod_projection", cancel_after)
    with pytest.raises(CancellationRequested):
        execute_pod_projection(ctx)
    assert list((tmp_path / "run").iterdir()) == []
