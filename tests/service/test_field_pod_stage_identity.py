"""Internal stage wiring only; production gate is not bypassed by public API."""
import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.execution import ExecutionShape, GraphExecutionProfile
from dsnnml.domain.initialization import execution_config_digest
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.models.reduction import PODFitReport, PODReducer
from dsnnml.service.gnn_execution import build_graph_native_field_snapshot, execute_graph_field_pod
from dsnnml.service.graph_field_adapters import _base_spec
from dsnnml.service.node_runner import (
    NodeExecutionContext,
    NodeExecutionEnvelope,
    NodeRuntimeResources,
)
from dsnnml.service.stage_manifest import stage_fingerprint
from tests.service.test_field_design_plan import recipe
from tests.service.test_gnn_execution import _bindings, _write_npz
from tests.service.test_gnn_pod_identity import definition, synthetic


def internal_profile():
    raw = recipe(3)
    graph = ModelGraph.from_dict(raw)
    # Deliberately construct an internal profile; public compile remains closed.
    return GraphExecutionProfile(ExecutionShape.FIELD_SURROGATE, graph, ExecutionPlanner.build(graph))


def test_loader_resolves_definition_without_mutating_graph(tmp_path):
    profile = internal_profile()
    before = profile.graph.to_dict()
    source = _write_npz(tmp_path / "field.npz", field_dim=12)
    result = build_graph_native_field_snapshot(profile, _bindings(profile, source))
    assert result.n_modes == 3 and result.energy_threshold == .99
    assert result.pod_definition == before["nodes"][0]["parameters"]["component_definition"]
    result.pod_definition["display_name"] = "local mutation"
    assert profile.graph.to_dict() == before


def context(root):
    root.mkdir(parents=True, exist_ok=True)
    source = root / "data.npz"
    np.savez(source, fields=np.arange(96, dtype=np.float32).reshape(8, 12))
    pinned = definition()
    inputs = {"snapshots": ArtifactRef.from_local_file("data", source, format="npz")}
    envelope = NodeExecutionEnvelope(graph_id="field", node_id="pod", component="PODReducer", stage_id="pod",
        input_ports=("snapshots",), output_ports=("coefficients",), inputs=inputs,
        parameters={"component_definition": pinned}, execution_fingerprint="a" * 64)
    runtime = NodeRuntimeResources.from_local_workspace("run", root, metadata={
        "execution_shape": "graph_native_explicit_field", "field_variables": ["pressure"],
        "split_seed": 42, "train_rows": 5, "pod_n_modes": 3, "pod_energy_threshold": .99,
        "pod_component_definition": copy.deepcopy(pinned)})
    return NodeExecutionContext(component="PODReducer", node_id="pod", stage_id="pod", inputs=inputs,
        envelope=envelope, runtime=runtime, execution_fingerprint="a" * 64)


def test_stage_writes_identity_and_actual_train_split(tmp_path, monkeypatch):
    ctx = context(tmp_path)
    calls = []

    def fake_fit(values, **kwargs):
        calls.append((values.clone(), kwargs))
        _, payload = synthetic()
        # Construct a reducer directly; synthetic tensor fixture is not a fit.
        from dsnnml.models.reduction import PODReducerConfig
        reducer = PODReducer(PODReducerConfig(**payload["config"]))
        reducer.load_state_dict(payload["state_dict"])
        return reducer, PODFitReport(**dict(payload["fit_report"], n_snapshots=len(values)))

    monkeypatch.setattr(PODReducer, "fit", fake_fit)
    result = execute_graph_field_pod(ctx)
    payload = torch.load(result.artifacts["checkpoint"], weights_only=True)
    assert payload["component_definition"] == ctx.parameters["component_definition"]
    assert calls[0][0].shape == (5, 12)
    assert calls[0][1] == {"n_modes": 3, "energy_threshold": .99, "field_variables": ["pressure"]}
    assert result.output_artifacts["coefficients"].checksum == "sha256:" + result.outputs["stage_state"]["checkpoint_sha256"]


@pytest.mark.parametrize("problem", ["missing", "version", "modes", "energy", "device", "duplicate"])
def test_stage_rejects_conflicting_identity_before_fit(tmp_path, monkeypatch, problem):
    ctx = context(tmp_path)
    if problem == "missing":
        ctx.runtime.metadata.pop("pod_component_definition")
    elif problem == "version":
        ctx.runtime.metadata["pod_component_definition"] = definition(version="2")
    elif problem == "modes":
        ctx.runtime.metadata["pod_n_modes"] = 2
    elif problem == "energy":
        ctx.runtime.metadata["pod_energy_threshold"] = .9
    elif problem == "device":
        ctx.runtime = replace(ctx.runtime, device="cuda:0")
    else:
        ctx.envelope.parameters["n_modes"] = 3
    monkeypatch.setattr(PODReducer, "fit", lambda *a, **kw: pytest.fail("must reject before fit"))
    with pytest.raises(ValueError):
        execute_graph_field_pod(ctx)
    assert not (tmp_path / "checkpoints").exists()


def test_adapter_transports_a_copy_of_identity():
    pinned = definition()
    ctx = SimpleNamespace(state={"pod_component_definition": pinned})
    result = _base_spec(ctx, {})
    result.runtime_metadata["pod_component_definition"]["display_name"] = "changed"
    assert pinned["display_name"] != "changed"


def test_definition_version_changes_resume_config_identity():
    profile = internal_profile()
    first = execution_config_digest(profile, {"initialization_policy": "runtime_policy"})
    profile.graph.nodes[0].parameters["component_definition"] = definition(version="2")
    assert first != execution_config_digest(profile, {"initialization_policy": "runtime_policy"})


@pytest.mark.parametrize("component", ["PODReducer", "GNNTopologyModel", "PODDecoder"])
def test_new_contract_separates_old_stage_fingerprints(component):
    profile = internal_profile()
    config_digest = execution_config_digest(profile, {"initialization_policy": "runtime_policy"})
    old = {"__graph_artifact_contract__": "5.0"}
    new = dict(old, __derived_pod_identity_contract__="1.0")
    assert stage_fingerprint(profile, component, inputs={}, execution_parameters=old, config_digest=config_digest) != (
        stage_fingerprint(profile, component, inputs={}, execution_parameters=new, config_digest=config_digest))
