import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.models.reduction import PODReducer
from dsnnml.service import gnn_candidate_stages as stages
from dsnnml.service.node_runner import (
    NodeExecutionContext,
    NodeExecutionEnvelope,
    NodeRuntimeResources,
)
from tests.service.test_gnn_candidate_runtime import prepared


def context(tmp_path, recipe, component, inputs, *, run="candidate", candidate_id="candidate-order", source="", device="cpu"):
    root = tmp_path / run
    root.mkdir(exist_ok=True)
    graph = ModelGraph.from_dict(recipe)
    node = next(node for node in graph.nodes if node.component == component)
    stage = "pod-stage" if component == "PODReducer" else "gnn-stage"
    fingerprint = "c" * 64
    envelope = NodeExecutionEnvelope(graph_id=graph.graph_id, component=component, node_id=node.node_id, stage_id=stage,
                                      input_ports=node.input_ports, output_ports=node.output_ports, inputs=inputs,
                                      parameters=node.parameters, execution_fingerprint=fingerprint)
    runtime = NodeRuntimeResources.from_local_workspace(run, root, device=device, metadata={
        "gnn_candidate": {"candidate_id": candidate_id, "recipe": recipe}, "resume_source_run_id": source})
    return NodeExecutionContext(component=component, node_id=node.node_id, stage_id=stage, inputs=inputs,
                                execution_fingerprint=fingerprint, envelope=envelope, runtime=runtime)


def pod_stage(tmp_path, recipe, ref, **kwargs):
    ctx = context(tmp_path, recipe, "PODReducer", {"snapshots": ArtifactRef.from_value(ref)}, **kwargs)
    return stages.execute_candidate_pod(ctx)


def gnn_stage(tmp_path, recipe, ref, pod, **kwargs):
    ctx = context(tmp_path, recipe, "GNNTopologyModel", {
        "conditions": ArtifactRef.from_value(ref), "coefficients": pod.output_artifacts["coefficients"],
    }, **kwargs)
    return stages.execute_candidate_gnn(ctx)


@pytest.mark.parametrize("device,aggregator", [("cpu", "sage"), ("cpu", "gat"), ("cuda:0", "sage"), ("cuda:0", "gat")])
def test_internal_stages_preserve_parent_pod_and_keep_epoch_until_delivery(tmp_path, monkeypatch, device, aggregator):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    parent, recipe, ref, payload, *_ = prepared(tmp_path, aggregator)
    recipe["nodes"][1]["parameters"]["batch_size"] = 2
    before = {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    monkeypatch.setattr(PODReducer, "fit", lambda *a, **kw: pytest.fail("candidate refitted POD"))
    pod = pod_stage(tmp_path, recipe, ref, device=device)
    result = gnn_stage(tmp_path, recipe, ref, pod, device=device)
    native = torch.load(result.artifacts["native_snapshot"], map_location="cpu", weights_only=True)
    checkpoint = torch.load(result.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    assert result.output_artifacts["predicted_coefficients"].version == "2.0"
    assert checkpoint["candidate_id"] == "candidate-order" and checkpoint["resumed_from_epoch"] == 0
    for key, value in payload["pod"]["state_dict"].items():
        assert torch.equal(value, checkpoint["pod"]["state_dict"][key])
        assert torch.equal(value, native["pod"]["state_dict"][key])
    assert len(list((tmp_path / "candidate/checkpoints/in_progress").glob("*-resume.json"))) == 1
    assert before == {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    events = [json.loads(line) for line in (tmp_path / "candidate/events.jsonl").read_text().splitlines()]
    assert len([event for event in events if event["event"] == "epoch"]) == 2
    assert not list((tmp_path / "candidate").rglob("*.tmp"))


def test_failed_native_delivery_retries_complete_epoch_without_new_updates(tmp_path, monkeypatch):
    _, recipe, ref, _, *_ = prepared(tmp_path)
    pod = pod_stage(tmp_path, recipe, ref)
    save = stages.save_gnn_snapshot
    def fail(*args, **kwargs):
        raise OSError("native delivery failed")
    monkeypatch.setattr(stages, "save_gnn_snapshot", fail)
    with pytest.raises(OSError, match="native delivery failed"):
        gnn_stage(tmp_path, recipe, ref, pod)
    source_root = tmp_path / "candidate/checkpoints/in_progress"
    before = {p: p.read_bytes() for p in source_root.iterdir()}
    monkeypatch.setattr(stages, "save_gnn_snapshot", save)
    pod = pod_stage(tmp_path, recipe, ref, run="retry", source="candidate")
    result = gnn_stage(tmp_path, recipe, ref, pod, run="retry", source="candidate")
    payload = torch.load(result.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    assert payload["resumed_from_epoch"] == 2 and payload["resume_source_job_id"] == "candidate"
    events = [json.loads(line) for line in (tmp_path / "retry/events.jsonl").read_text().splitlines()]
    assert not [event for event in events if event["event"] == "epoch"]
    assert before == {p: p.read_bytes() for p in source_root.iterdir()}
    # A further delivery failure must not make retry-of-retry restart training.
    own_manifests = list((tmp_path / "retry/checkpoints/in_progress").glob("*-resume.json"))
    assert len(own_manifests) == 1
    assert json.loads(own_manifests[0].read_text())["completed_epoch"] == 2
    third_pod = pod_stage(tmp_path, recipe, ref, run="retry-again", source="retry")
    third = gnn_stage(tmp_path, recipe, ref, third_pod, run="retry-again", source="retry")
    assert third.outputs["stage_state"]["resumed_from_epoch"] == 2
    assert third.outputs["stage_state"]["resume_source_job_id"] == "retry"


def test_retry_of_pre_training_failure_starts_from_parent_without_epoch(tmp_path):
    _, recipe, ref, _, *_ = prepared(tmp_path)
    (tmp_path / "failed-before-training").mkdir()
    pod = pod_stage(tmp_path, recipe, ref, source="failed-before-training")
    result = gnn_stage(tmp_path, recipe, ref, pod, source="failed-before-training")
    assert result.outputs["stage_state"]["resumed_from_epoch"] == 0


@pytest.mark.parametrize("problem", ["checksum", "external", "candidate", "parent_tag", "pod", "report"])
def test_wrong_upstream_pod_is_rejected_before_training(tmp_path, monkeypatch, problem):
    _, recipe, ref, _, *_ = prepared(tmp_path)
    pod = pod_stage(tmp_path, recipe, ref)
    path = Path(pod.artifacts["checkpoint"])
    if problem == "checksum":
        path.write_bytes(path.read_bytes() + b"changed")
    elif problem == "external":
        external = tmp_path / "external.pt"
        external.write_bytes(path.read_bytes())
        pod.output_artifacts["coefficients"] = ArtifactRef.from_local_file("external", external, format="application/x-pytorch")
    else:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if problem == "candidate":
            payload["candidate_id"] = "another"
        elif problem == "parent_tag":
            payload["incremental"]["parent_job_id"] = "another"
        elif problem == "pod":
            payload["state_dict"]["field_mean"].add_(1)
        else:
            payload["fit_report"]["n_snapshots"] += 1
        torch.save(payload, path)
        pod.output_artifacts["coefficients"] = ArtifactRef.from_local_file("changed", path, format="application/x-pytorch")
    monkeypatch.setattr(stages, "fit_gnn_candidate", lambda *a, **kw: pytest.fail("invalid POD trained"))
    with pytest.raises(ValueError):
        gnn_stage(tmp_path, recipe, ref, pod)


def test_another_candidate_cannot_resume_same_model_and_data(tmp_path):
    _, recipe, ref, _, *_ = prepared(tmp_path)
    pod = pod_stage(tmp_path, recipe, ref)
    gnn_stage(tmp_path, recipe, ref, pod)
    other_pod = pod_stage(tmp_path, recipe, ref, run="other", candidate_id="other-order")
    with pytest.raises(ValueError, match="identity"):
        gnn_stage(tmp_path, recipe, ref, other_pod, run="other", candidate_id="other-order", source="candidate")


def test_runtime_cannot_replace_frozen_node_parameters(tmp_path):
    _, recipe, ref, _, *_ = prepared(tmp_path)
    ctx = context(tmp_path, recipe, "PODReducer", {"snapshots": ArtifactRef.from_value(ref)})
    changed = copy.deepcopy(recipe)
    changed["nodes"][0]["parameters"]["n_modes"] = 4
    ctx.runtime.metadata["gnn_candidate"]["recipe"] = changed
    with pytest.raises(ValueError, match="does not match node"):
        stages.execute_candidate_pod(ctx)


def decoder_context(tmp_path, recipe, ref, result):
    ctx = context(tmp_path, recipe, "PODDecoder", {"coefficients": result.output_artifacts["predicted_coefficients"]})
    ctx.runtime.metadata.update(source_artifact=ref, stage_results=[])
    return ctx


@pytest.mark.parametrize("aggregator,assessment", [("sage", False), ("gat", False), ("sage", True)])
def test_decoder_delivers_full_fields_and_candidate_card(tmp_path, monkeypatch, aggregator, assessment):
    from dsnnml.models.gnn_topology import GNNTopologyConfig, GNNTopologyModel
    from dsnnml.models.reduction import PODReducerConfig
    from dsnnml.service import gnn_execution

    parent, recipe, ref, payload, *_ = prepared(tmp_path, aggregator)
    if assessment:
        model = GNNTopologyModel(GNNTopologyConfig(**payload["config"]))
        reducer = PODReducer(PODReducerConfig(**payload["pod"]["config"]))
        reducer.load_state_dict(payload["pod"]["state_dict"])
        model.attach_pod(reducer).load_state_dict(payload["state_dict"])
        path = parent / "onnx/blackbox_step.onnx"
        assert gnn_execution._export_graph_field_onnx(model, model.config.cond_dim, path, "cpu")
        incremental = recipe["nodes"][1]["parameters"]["incremental"]
        incremental["model_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        incremental["assessment"] = {"retention_data": copy.deepcopy(ref), "adaptation_data": copy.deepcopy(ref)}
    before = {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    monkeypatch.setattr(gnn_execution, "_graph_field_onnx_latency", lambda *a: {})
    pod = pod_stage(tmp_path, recipe, ref)
    gnn = gnn_stage(tmp_path, recipe, ref, pod)
    rng = torch.get_rng_state().clone()
    result = stages.execute_candidate_decoder(decoder_context(tmp_path, recipe, ref, gnn))
    assert torch.equal(rng, torch.get_rng_state())
    card = json.loads((tmp_path / "candidate/card.json").read_text(encoding="utf-8"))
    assert card == json.loads((tmp_path / "candidate/decoder/base_card.json").read_text(encoding="utf-8"))
    lineage = card["training"]["incremental"]
    assert lineage == result.outputs["summary"]["incremental"]
    assert lineage["pod_policy"] == "frozen_parent_basis_and_mean" and lineage["auto_publish"] is False
    assert lineage["catastrophic_forgetting_evaluated"] is assessment
    assert Path(result.artifacts["onnx_step_model"]).is_file()
    assert result.output_artifacts["reconstructed_field"].format == "onnx"
    if assessment:
        report = card["evaluation"]["candidate_assessment"]
        assert report == result.outputs["summary"]["candidate_assessment"]
        assert report["observation_unit"] == "field_sample" and report["production_approved"] is False
        assert report["datasets"]["retention_data"]["sample_count"] == 3
    assert list((tmp_path / "candidate/checkpoints/in_progress").glob("*-resume.json"))
    assert before == {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}


@pytest.mark.parametrize("problem", ["candidate", "lineage", "pod", "tensor", "checksum"])
def test_decoder_rejects_invalid_candidate_before_delivery(tmp_path, monkeypatch, problem):
    from dsnnml.service import gnn_execution

    _, recipe, ref, *_ = prepared(tmp_path)
    pod = pod_stage(tmp_path, recipe, ref)
    gnn = gnn_stage(tmp_path, recipe, ref, pod)
    path = Path(gnn.artifacts["checkpoint"])
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if problem == "candidate":
        payload["candidate_id"] = "other"
    elif problem == "lineage":
        payload["incremental"]["auto_publish"] = True
    elif problem == "pod":
        payload["pod"]["state_dict"]["field_mean"].add_(1)
    elif problem == "tensor":
        payload["state_dict"]["node_pos"].add_(1)
    torch.save(payload, path)
    if problem != "checksum":
        gnn.output_artifacts["predicted_coefficients"] = ArtifactRef.from_local_file("changed", path, kind="stage_output",
                                                                                    format="application/x-pytorch", version="2.0")
    monkeypatch.setattr(gnn_execution, "execute_graph_field_decoder", lambda *a: pytest.fail("invalid candidate delivered"))
    with pytest.raises(ValueError):
        stages.execute_candidate_decoder(decoder_context(tmp_path, recipe, ref, gnn))
    assert not (tmp_path / "candidate/card.json").exists()
    assert list((tmp_path / "candidate/checkpoints/in_progress").glob("*-resume.json"))


def test_failed_decoder_export_is_not_success_and_keeps_epoch(tmp_path, monkeypatch):
    from dsnnml.service import gnn_execution

    _, recipe, ref, *_ = prepared(tmp_path)
    pod = pod_stage(tmp_path, recipe, ref)
    gnn = gnn_stage(tmp_path, recipe, ref, pod)
    monkeypatch.setattr(gnn_execution, "_export_graph_field_onnx", lambda *a: None)
    with pytest.raises(ValueError, match="ONNX export failed"):
        stages.execute_candidate_decoder(decoder_context(tmp_path, recipe, ref, gnn))
    assert list((tmp_path / "candidate/checkpoints/in_progress").glob("*-resume.json"))


def test_candidate_evaluation_batches_and_centered_relative_l2(tmp_path, monkeypatch):
    from dsnnml.models.gnn_topology import GNNTopologyConfig, GNNTopologyModel
    from dsnnml.models.reduction import PODReducerConfig
    from dsnnml.service.gnn_candidate_data import open_gnn_candidate_data
    from dsnnml.service.gnn_candidate_runtime import resolved_candidate_parameters
    from dsnnml.training.metrics import compute_metrics

    _, recipe, ref, payload, *_ = prepared(tmp_path)
    model = GNNTopologyModel(GNNTopologyConfig(**payload["config"]))
    reducer = PODReducer(PODReducerConfig(**payload["pod"]["config"]))
    reducer.load_state_dict(payload["pod"]["state_dict"])
    model.attach_pod(reducer).load_state_dict(payload["state_dict"])
    model.eval()
    with open_gnn_candidate_data(ref, resolved_candidate_parameters(ModelGraph.from_dict(recipe))) as (_, data, _):
        conditions = torch.from_numpy(data.conditions[data.holdout])
        fields = torch.from_numpy(data.fields[data.holdout])
    with torch.no_grad():
        predicted = model.reconstruct(conditions)
    expected = compute_metrics(predicted.reshape(-1, 1), fields.reshape(-1, 1), ["distortion_field"])
    relative = ((fields - predicted).norm(dim=-1) / (fields - reducer.field_mean).norm(dim=-1).clamp(min=1e-12)).mean()
    sizes, original = [], model.reconstruct
    def reconstruct(batch):
        sizes.append(len(batch))
        return original(batch)
    monkeypatch.setattr(model, "reconstruct", reconstruct)
    actual, actual_relative, residuals = stages.evaluate_candidate_field(model, reducer, conditions, fields, 2)
    assert residuals is None
    assert sizes == [2, 1]
    assert actual.r2 == pytest.approx(expected.r2, rel=1e-5, abs=1e-6)
    assert actual.rmse == pytest.approx(expected.rmse, rel=1e-5)
    assert actual_relative == pytest.approx(float(relative), rel=1e-5)
