import hashlib
import json
from dataclasses import replace

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.node_runner import (
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeRuntimeResources,
)
from dsnnml.service.stage_manifest import StageManifestStore
from dsnnml.service.temporal_snapshot import validate_temporal_snapshot
from tests.service.test_temporal_candidate_assessment import export
from tests.service.test_temporal_candidate_runtime import preparation
from tests.service.test_temporal_field_execution import run
from tests.service.test_temporal_snapshot import FP, valid_payload  # noqa: F401


def setup(tmp_path, payload, *, assessment=False):
    parent, recipe, ref, _ = preparation(tmp_path, payload)
    fit = validate_temporal_snapshot(payload, node_id="lstm", execution_fingerprint=FP)
    model = export(fit.model)
    (parent / "onnx/blackbox_step.onnx").write_bytes(model)
    spec = recipe["nodes"][1]["parameters"]["incremental"]
    spec["model_sha256"] = hashlib.sha256(model).hexdigest()
    if assessment:
        spec["assessment"] = {role: ref for role in ("retention_data", "adaptation_data")}
    return recipe, ref


def chain(root, recipe, ref, *, device="cpu", process=False, source_id="", candidate_id="candidate-a", after_stage=None):
    root.mkdir(exist_ok=True)
    observer = StageManifestStore(root / "stages")
    results, upstream = [], None
    for index, node in enumerate(recipe["nodes"], 1):
        envelope = NodeExecutionEnvelope(graph_id=recipe["graph_id"], component=node["component"],
            node_id=node["node_id"], stage_id="stage-" + str(index),
            input_ports=tuple(node["input_ports"]), output_ports=tuple(node["output_ports"]),
            inputs={node["input_ports"][0]: ArtifactRef.from_value(ref) if upstream is None else upstream},
            parameters=node["parameters"], execution_fingerprint=str(index) * 64)
        runtime = NodeRuntimeResources.from_local_workspace(root.name, root, device=device, metadata={
            "execution_shape": "same_grid_temporal_v1", "source_artifact": ref,
            "data_parameters": recipe["metadata"]["temporal_data"], "executor": "node_process",
            "resume_source_run_id": source_id,
            "temporal_candidate": {"candidate_id": candidate_id, "recipe": recipe}})
        result = run(NodeExecutionRequest(request_id="request-" + str(index), envelope=envelope, runtime=runtime),
                      process=process, observer=observer)
        results.append(result)
        if after_stage is not None:
            after_stage(index, result)
        upstream = next(iter(result.output_artifacts.values()))
    return results


@pytest.mark.parametrize("device,process", [("cpu", False), ("cuda:0", False), ("cpu", True)])
def test_three_candidate_nodes_deliver_frozen_origin_and_paired_onnx(tmp_path, valid_payload, device, process):  # noqa: F811
    import torch

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    recipe, ref = setup(tmp_path, valid_payload, assessment=True)
    before = {p: p.read_bytes() for p in (tmp_path / "parent").rglob("*") if p.is_file()}
    results = chain(tmp_path / "candidate", recipe, ref, device=device, process=process)
    summary = results[-1].outputs["summary"]
    assert summary["resumed_from_epoch"] == 0
    assert summary["candidate_assessment"]["observation_unit"] == "next_field_target"
    assert not summary["incremental"]["auto_publish"]
    card = json.loads((tmp_path / "candidate/card.json").read_text(encoding="utf-8"))
    assert card["normalization"]["fit_split"] == "parent_train"
    assert card["training"]["resume_supported"] is True
    assert card["training"]["training_evidence"]["frozen_parent"]["pod_source_identity"] == valid_payload["source_identity"]
    assert list((tmp_path / "candidate/checkpoints/in_progress").glob("*-resume.json"))
    assert before == {p: p.read_bytes() for p in (tmp_path / "parent").rglob("*") if p.is_file()}


def test_native_failure_then_two_final_epoch_retries_keep_owned_progress(tmp_path, valid_payload, monkeypatch):  # noqa: F811
    import dsnnml.service.temporal_candidate_stages as module

    recipe, ref = setup(tmp_path, valid_payload)
    original = module.save_temporal_candidate

    def fail(*args, **kwargs):
        raise RuntimeError("native delivery failure")

    monkeypatch.setattr(module, "save_temporal_candidate", fail)
    with pytest.raises(Exception, match="native delivery failure"):
        chain(tmp_path / "first", recipe, ref)
    with pytest.raises(Exception, match="native delivery failure"):
        chain(tmp_path / "second", recipe, ref, source_id="first")
    assert list((tmp_path / "second/checkpoints/in_progress").glob("*-resume.json"))
    monkeypatch.setattr(module, "save_temporal_candidate", original)
    results = chain(tmp_path / "third", recipe, ref, source_id="second")
    assert results[-1].outputs["summary"]["resumed_from_epoch"] == 2
    assert results[-1].outputs["summary"]["resume_source_job_id"] == "second"
    assert list((tmp_path / "third/checkpoints/in_progress").glob("*-resume.json"))


def test_another_candidate_cannot_restore_progress(tmp_path, valid_payload):  # noqa: F811
    recipe, ref = setup(tmp_path, valid_payload)
    chain(tmp_path / "first", recipe, ref)
    with pytest.raises(Exception, match="identity/configuration mismatch"):
        chain(tmp_path / "other", recipe, ref, source_id="first", candidate_id="candidate-b")


def test_decoder_rejects_resigned_but_changed_frozen_scales(tmp_path, valid_payload):  # noqa: F811
    import torch

    recipe, ref = setup(tmp_path, valid_payload)

    def mutate(index, result):
        if index != 2:
            return
        reference = result.output_artifacts["predicted_coefficients"]
        path = reference.local_path()
        payload = torch.load(path, weights_only=True)
        payload["state_dict"]["network.input_std"].add_(1)
        payload["state_dict"]["network.output_std"].add_(1)
        torch.save(payload, path)
        result.output_artifacts["predicted_coefficients"] = replace(reference,
            checksum="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest())

    with pytest.raises(Exception, match="lineage/evidence mismatch"):
        chain(tmp_path / "candidate", recipe, ref, after_stage=mutate)
    assert not (tmp_path / "candidate/card.json").exists()


def test_assessment_failure_preserves_epoch_and_retries_without_updates(tmp_path, valid_payload, monkeypatch):  # noqa: F811
    import dsnnml.service.temporal_candidate_assessment as module

    recipe, ref = setup(tmp_path, valid_payload, assessment=True)
    original = module.compare_temporal_models

    def fail(*args, **kwargs):
        raise RuntimeError("assessment failure")

    monkeypatch.setattr(module, "compare_temporal_models", fail)
    with pytest.raises(Exception, match="assessment failure"):
        chain(tmp_path / "first", recipe, ref)
    assert not (tmp_path / "first/card.json").exists()
    assert list((tmp_path / "first/checkpoints/in_progress").glob("*-resume.json"))
    monkeypatch.setattr(module, "compare_temporal_models", original)
    results = chain(tmp_path / "second", recipe, ref, source_id="first")
    assert results[-1].outputs["summary"]["resumed_from_epoch"] == 2
    assert results[-1].outputs["summary"]["candidate_assessment"]["status"] == "review_required"
