"""Minimal authorized CPU transfer acceptance; temporary artifacts and local HTTP only."""

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cnn_architecture import validate_cnn_definition
from dsnnml.models.cnn_designed import build_cnn_model
from dsnnml.service.app import create_app
from dsnnml.service.cnn_execution import _parameters, execute_cnn_field
from dsnnml.service.cnn_incremental import load_parent
from dsnnml.service.cnn_transfer import prepare_cnn_transfer
from tests.domain.test_cnn_transfer import convert
from tests.domain.test_cnn_update import policy
from tests.service.test_cnn_api import _dataset, _request, _wait
from tests.service.test_cnn_design import apply_definition
from tests.service.test_cnn_resume import _interrupted, _same_training, _store
from tests.service.test_cnn_update import parent_and_candidate, snapshot


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    def forbidden(*args, **kwargs):
        raise AssertionError("no GPU enumeration")
    monkeypatch.setattr(torch.cuda, "device_count", forbidden)


def setup_transfer(tmp_path, custom=False, batch=False, change="head", head_only=True):
    parent, make = parent_and_candidate(tmp_path, custom, None, batch)
    (tmp_path / "parent/order.json").write_text(json.dumps({"recipe_snapshot": {"nodes": [{
        "component": "CNNFieldEncoder", "parameters": snapshot(parent)["parameters"]}]}}), encoding="utf-8")
    def candidate(name, source=""):
        context = make(name, source)
        mapping = [{"source": "blocks.0", "target": "blocks.0"}]
        if head_only:
            mapping.append({"source": "blocks.1", "target": "blocks.1"})
        context.payload["parameters"] = convert(context.parameters, change=change, mapping=mapping,
            update=policy() if head_only else policy("all", "update_selected"))
        return context
    return parent, candidate


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("change", ["head", "width"])
def test_exact_installation_reports_every_key_and_preserves_initialization(tmp_path, custom, change):
    parent, candidate = setup_transfer(tmp_path, custom, change=change, head_only=change == "head")
    context = candidate("child")
    parameters = _parameters(context)
    torch.random.default_generator.manual_seed(parameters["seed"])
    model = build_cnn_model(parameters)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    payload = snapshot(parent)
    old = Path(parent.artifacts["checkpoint"]).read_bytes()
    rng = torch.get_rng_state().clone()
    with torch.device("meta"):
        meta = build_cnn_model(parameters)
    digest = context.inputs["training_data"].checksum.split(":")[-1]
    _, report, mapping = prepare_cnn_transfer(payload, parameters, meta, digest)
    assert torch.equal(rng, torch.get_rng_state())
    _, lineage = load_parent(context, parameters, model, digest)
    assert lineage["transfer_plan"] == report
    assert {row["target_key"] for row in report["target_state"]} == set(model.state_dict())
    for row in report["target_state"]:
        key = row["target_key"]
        expected = (before[key] if row["action"] == "initialize" else
                    torch.zeros_like(before[key]) if row["action"] == "reset_batch_counter" else payload["state_dict"][row["source_key"]])
        assert torch.equal(model.state_dict()[key], expected), key
    assert set(report["unused_source_keys"]) == set(payload["state_dict"]) - set(mapping.values())
    assert old == Path(parent.artifacts["checkpoint"]).read_bytes()
    result = execute_cnn_field(context)
    assert result.outputs["summary"]["incremental"]["transfer_plan"] == report
    assert json.loads(Path(result.artifacts["report"]).read_text(encoding="utf-8"))["evaluation"]["onnx_parity"]["passed"]


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("head_only", [False, True])
def test_transfer_epoch_and_batch_recovery_matches_uninterrupted(tmp_path, custom, batch, head_only):
    parent, candidate = setup_transfer(tmp_path, custom, batch, head_only=head_only)
    expected = execute_cnn_field(candidate("baseline"))
    _interrupted(candidate("source"), point="cnn_batch_checkpoint_complete" if batch else "cnn_epoch_complete", occurrence=1)
    result = execute_cnn_field(candidate("retry", "source"))
    _same_training(expected, result)
    assert snapshot(parent)["parameters"].get("component_definition") != snapshot(result)["parameters"]["component_definition"]


@pytest.mark.parametrize("fault", ["mapping", "definition", "seed", "adam", "frozen", "missing", "corrupt"])
def test_transfer_invalid_recovery_never_restarts(tmp_path, fault):
    _, candidate = setup_transfer(tmp_path)
    source = candidate("source")
    payload = _interrupted(source, point="cnn_epoch_complete", occurrence=1)
    if fault == "missing":
        _store(source).clear()
    elif fault == "corrupt":
        _store(source).manifest_path.write_text("{}", encoding="utf-8")
    else:
        if fault == "mapping":
            payload["parameters"]["incremental"]["transfer"]["module_mapping"].pop()
        elif fault == "definition":
            payload["parameters"]["component_definition"]["architecture"]["head"]["activation"] = "relu"
        elif fault == "seed":
            payload["parameters"]["seed"] += 1
        elif fault == "adam":
            next(iter(payload["optimizer_state_dict"]["state"].values()))["step"].add_(1)
        else:
            payload["model_state_dict"]["conv.0.weight"].add_(1)
        _store(source).save(payload, completed_epoch=1)
    with pytest.raises(ValueError, match="CNN"):
        execute_cnn_field(candidate("retry", "source"))
    assert not (tmp_path / "retry/card.json").exists()


def test_unused_invalid_parent_tensor_is_not_silently_ignored(tmp_path):
    parent, candidate = setup_transfer(tmp_path)
    context = candidate("child")
    parameters = _parameters(context)
    payload = snapshot(parent)
    payload["state_dict"]["head.weight"].fill_(float("nan"))
    with torch.device("meta"):
        model = build_cnn_model(parameters)
    with pytest.raises(ValueError, match="parent tensor"):
        prepare_cnn_transfer(payload, parameters, model, "f" * 64)


@pytest.mark.parametrize("defect", ["hpo", "structure"])
def test_execution_cannot_bypass_parent_order_validation(tmp_path, defect):
    _, candidate = setup_transfer(tmp_path)
    path = tmp_path / "parent/order.json"
    order = json.loads(path.read_text(encoding="utf-8"))
    params = order["recipe_snapshot"]["nodes"][0]["parameters"]
    params["hpo" if defect == "hpo" else "channels"] = {} if defect == "hpo" else [8, 8]
    path.write_text(json.dumps(order), encoding="utf-8")
    with pytest.raises(ValueError):
        execute_cnn_field(candidate("child"))
    assert not (tmp_path / "child/card.json").exists()


def test_entire_builtin_head_can_map_to_sequential_head_explicitly(tmp_path):
    parent, candidate = setup_transfer(tmp_path)
    context = candidate("child")
    params = snapshot(parent)["parameters"]
    params["incremental"] = context.parameters["incremental"]
    context.payload["parameters"] = convert(params, change="none", mapping=[
        {"source": name, "target": name} for name in ("blocks.0", "blocks.1", "head")])
    parameters = _parameters(context)
    with torch.device("meta"):
        model = build_cnn_model(parameters)
    _, report, mapping = prepare_cnn_transfer(snapshot(parent), parameters, model, "f" * 64)
    assert mapping["head.0.weight"] == "head.weight"
    assert mapping["head.0.bias"] == "head.bias"
    assert not report["unused_source_keys"]
    assert not any(item["action"] == "initialize" for item in report["target_state"])


def test_relocated_block_uses_explicit_map_not_same_tensor_path(tmp_path):
    parent, candidate = setup_transfer(tmp_path)
    context = candidate("child")
    parameters = context.payload["parameters"]
    definition = parameters["component_definition"]
    definition.pop("definition_sha256")
    definition["architecture"]["blocks"].insert(1, copy.deepcopy(definition["architecture"]["blocks"][0]))
    parameters["component_definition"] = validate_cnn_definition(definition, require_digest=False)
    parameters["incremental"]["transfer"]["module_mapping"][1]["target"] = "blocks.2"
    parameters["incremental"]["update_policy"] = policy("all", "update_selected")
    with torch.device("meta"):
        model = build_cnn_model(parameters)
    _, report, mapping = prepare_cnn_transfer(snapshot(parent), parameters, model, "f" * 64)
    assert mapping["conv.6.weight"] == "conv.3.weight"
    assert any(row["target_key"] == "conv.3.weight" and row["action"] == "initialize" for row in report["target_state"])
    result = execute_cnn_field(context)
    assert result.outputs["summary"]["incremental"]["transfer_plan"] == report


@pytest.mark.parametrize("custom", [False, True])
def test_public_transfer_preview_assessment_restart_retry_generation_and_retrain(tmp_path, monkeypatch, custom):
    from tests.service.test_cnn_resume_api import _inline_runner

    path = tmp_path / "parent.npz"
    arrays = _dataset(path)
    arrays["train_targets"] += .1
    new = tmp_path / "new.npz"
    np.savez(new, **arrays)
    request = _request(path)
    parameters = request["recipe_snapshot"]["nodes"][0]["parameters"]
    if custom:
        apply_definition(parameters)
    parameters.update(epochs=2, checkpoint_interval_batches=1)
    mapped = [{"source": "blocks.0", "target": "blocks.0"}, {"source": "blocks.1", "target": "blocks.1"}]
    target = convert(parameters, mapping=mapped, update=policy())
    def ref(file):
        return ArtifactRef.from_local_file(file.stem, file, format="npz", kind="dataset", metadata={
            "contract_id": "grid-supervised-v1", "dataset_version": file.stem,
            "input_variables": parameters["input_variables"], "output_variables": parameters["output_variables"]}).to_dict()
    body = {"artifact": ref(new), "reason": "CNN structure transfer CPU acceptance", "epochs": 2, "batch_size": 4,
            "cnn_update_policy": policy(), "cnn_transfer": {"target_definition": target["component_definition"],
                "module_mapping": mapped, "initialization": "pytorch_default_seeded"},
            "assessment": {"retention_data": ref(path), "adaptation_data": ref(new)}}
    jobs = tmp_path / "jobs"
    failure = {"enabled": False}
    replace = os.replace
    def fail_pointer(src, dst, *args, **kwargs):
        if failure["enabled"] and Path(dst).parent.name == "in_progress" and Path(dst).name.endswith("-resume.json"):
            if json.loads(Path(src).read_text(encoding="utf-8"))["completed_epoch"] == 2:
                raise OSError("injected transfer checkpoint outage")
        return replace(src, dst, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_pointer)
        with TestClient(create_app(jobs_dir=jobs, runner=_inline_runner())) as client:
            response = client.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            parent = response.json()["job_id"]
            assert _wait(client, parent)["status"] == "succeeded"
            parent_before = (jobs / parent / "cnn/cnn_field.pt").read_bytes()
            invalid = copy.deepcopy(body)
            invalid["cnn_transfer"]["module_mapping"][0]["source"] = "head"
            response = client.post(f"/jobs/{parent}/candidates", json=invalid)
            assert response.status_code == 422 and response.json()["error"]["code"] == "CNN_TRANSFER_INVALID", response.text
            preview = client.post(f"/jobs/{parent}/candidates/validate", json=body)
            assert preview.status_code == 200 and preview.json()["eligible"], preview.text
            plan = preview.json()["cnn_transfer_plan"]
            assert plan["function_equivalence_verified"] is False
            assert preview.json()["assessment_status"] == "files_validated"
            assert len(client.get("/jobs").json()["jobs"]) == 1
            failure["enabled"] = True
            response = client.post(f"/jobs/{parent}/candidates", json=body)
            assert response.status_code == 202, response.text
            failed = response.json()["job_id"]
            status = _wait(client, failed)
            assert status["status"] == "failed" and "checkpoint outage" in status["error"], status
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post(f"/jobs/{failed}/retry", json={"idempotency_key": "transfer-retry"})
        assert response.status_code == 202, response.text
        child = response.json()["job_id"]
        status = _wait(client, child)
        assert status["status"] == "succeeded", status
        assert status["summary"]["incremental"]["transfer_plan"] == plan
        assert status["summary"]["candidate_assessment"]["status"] == "review_required"
        assert status["summary"]["resumed_from_epoch"] == 1
        assert client.get(f"/jobs/{child}/model").status_code == 200
        card = client.get(f"/jobs/{child}/card").json()
        assert card["training"]["incremental"]["transfer_plan"] == plan
        child_before = (jobs / child / "cnn/cnn_field.pt").read_bytes()
        # A transferred child is a valid parent; omission does not repeat transfer.
        arrays["train_targets"] += .1
        next_data = tmp_path / "next.npz"
        np.savez(next_data, **arrays)
        response = client.post(f"/jobs/{child}/candidates", json={"artifact": ref(next_data), "reason": "next generation", "epochs": 1})
        assert response.status_code == 202, response.text
        next_id = response.json()["job_id"]
        status = _wait(client, next_id)
        assert status["status"] == "succeeded", status
        assert "transfer_plan" not in status["summary"]["incremental"]
        response = client.post(f"/jobs/{child}/retrain", json={"idempotency_key": "transfer-retrain"})
        assert response.status_code == 202, response.text
        fresh = response.json()["job_id"]
        status = _wait(client, fresh)
        assert status["status"] == "succeeded", status
        fresh_report = json.loads((jobs / fresh / "cnn/report.json").read_text(encoding="utf-8"))
        assert "incremental" not in fresh_report["parameters"]
        assert fresh_report["parameters"]["component_definition"] == target["component_definition"]
        assert parent_before == (jobs / parent / "cnn/cnn_field.pt").read_bytes()
        assert child_before == (jobs / child / "cnn/cnn_field.pt").read_bytes()
