"""SAC static declarations do not grant eligibility or bypass dedicated admission."""

import json
from pathlib import Path

import pytest

from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.domain.sac_architecture import validate_sac_definition
from dsnnml.domain.training_capabilities import training_capabilities
from dsnnml.service.candidate_parent import CandidateParentError, inspect_candidate_parent


def test_sac_http_adapter_preserves_other_models_and_sanitizes_errors(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from dsnnml.service import sac_candidate_api

    def forbidden(*args, **kwargs):
        pytest.fail("other models must not start SAC numerical workers")

    monkeypatch.setattr(sac_candidate_api, "sac_parent_preview", forbidden)
    repository = SimpleNamespace(get_run_with_order=lambda job: {
        "order": {"recipe_snapshot": {"nodes": [{"component": "CNNFieldEncoder"}]}}})
    assert sac_candidate_api.parent_report(repository, tmp_path, "parent") is None
    repository.get_run_with_order = lambda job: {
        "order": {"recipe_snapshot": {"nodes": [{"component": "SACAgent"}]}}}

    def invalid(*args, **kwargs):
        raise ValueError("private path and raw decoder exception")

    monkeypatch.setattr(sac_candidate_api, "sac_parent_preview", invalid)
    report = sac_candidate_api.parent_report(repository, tmp_path, "parent")
    assert report["check_scope"] == "sac_parent_numerical"
    assert not report["eligible"] and report["submission_status"] == "not_available"
    assert "private" not in json.dumps(report)


@pytest.mark.parametrize("custom", [False, True])
def test_success_label_and_custom_architecture_do_not_grant_sac_candidate(tmp_path, custom):
    parameters = {"episodes": 2, "horizon": 4, "batch_size": 2}
    if custom:
        path = Path(__file__).resolve().parents[2] / "contracts/examples/sac-component-definition.json"
        parameters["component_definition"] = validate_sac_definition(
            json.loads(path.read_text(encoding="utf-8")), require_digest=False)
    else:
        parameters["hidden"] = 4
    graph = {"graph_id": "sac-gate", "name": "SAC gate fixture", "training_mode": "staged",
             "output_node": "agent", "edges": [], "nodes": [{"node_id": "agent",
             "component": "SACAgent", "kind": "neural_network", "trainable": True,
             "input_ports": ["environment"], "output_ports": ["policy"], "parameters": parameters}]}
    model_graph = ModelGraph.from_dict(graph)
    profile = GraphExecutionProfile.compile(model_graph, ExecutionPlanner.build(model_graph))
    modes = {item["operation"]: item for item in training_capabilities(profile)["modes"]}
    assert modes["fine_tune"]["status"] == "conditional"
    assert modes["fine_tune"]["endpoint"] == "POST /jobs/{job_id}/sac-candidates"
    assert modes["retrain"]["status"] == "conditional"
    assert "parameters.checkpoint_interval_steps" in modes["fine_tune"]["editable_fields"]
    root = tmp_path / "parent"
    root.mkdir()
    order = root / "order.json"
    order.write_text(json.dumps({"recipe_snapshot": graph}), encoding="utf-8")
    before = order.read_bytes()
    # Deliberately a metadata fixture, not a trained parent or fabricated acceptance.
    with pytest.raises(CandidateParentError) as caught:
        inspect_candidate_parent({"job_id": "parent", "status": "succeeded"},
                                 order, root / "onnx/blackbox_step.onnx")
    assert caught.value.code == "CANDIDATE_PARENT_UNSUPPORTED"
    assert order.read_bytes() == before
    assert sorted(p.name for p in root.iterdir()) == ["order.json"]
