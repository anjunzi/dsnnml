"""Real storage faults must not become semantic approval after rehashing."""

import hashlib
import io
import json
from contextlib import contextmanager

import pytest
import torch

from tests.service.test_cnn_temporal_semantics_source_authority_api import live_chain as live_chain
from tests.service.test_cnn_temporal_source import files


@contextmanager
def replaced_delivery(root, name, transform):
    """Test-owned corruption plus consistent byte declarations, never production repair."""
    commit_path = root / "cnn_temporal_delivery.json"
    commit = json.loads(commit_path.read_bytes())
    public = {"model.pt": "model.pt", "report.json": "report.json"}[name]
    path = root / "cnn_temporal" / public
    original = path.read_bytes()
    altered = transform(original)
    evidence = {"size_bytes": len(altered), "sha256": hashlib.sha256(altered).hexdigest()}
    targets = [path, root / commit["generation"] / name]
    json_paths = [commit_path, root / "cnn_temporal_publication.json"]
    saved = {p: p.read_bytes() for p in targets + json_paths}
    try:
        for p in targets:
            p.write_bytes(altered)
        commit["files"][name] = evidence
        commit_path.write_text(json.dumps(commit), encoding="utf-8")
        publication = json.loads(saved[json_paths[1]])
        publication["files"]["cnn_temporal/" + public] = evidence
        json_paths[1].write_text(json.dumps(publication), encoding="utf-8")
        yield
    finally:
        for p, raw in saved.items():
            p.write_bytes(raw)


def assert_invalid_unchanged(client, root, source, data):
    before = files(root), files(source), files(data)
    endpoint = f"/jobs/{root.name}"
    public = client.get(endpoint).json()
    files_response = client.post(endpoint + "/cnn-temporal-artifacts/validate")
    assert files_response.json()["status"] == "files_verified", files_response.text
    response = client.post(endpoint + "/cnn-temporal-semantics/validate")
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["status"] == "invalid", report
    assert report["issues"][0]["code"] == "SEMANTICS_INVALID"
    assert report["checks"] == [] and report["model_identity"] is None
    assert not report["training_performed"] and not report["cleanup_allowed"]
    assert (files(root), files(source), files(data)) == before
    assert client.get(endpoint).json() == public


def test_complete_payload_report_is_read_only_and_bound_to_delivered_model(live_chain):
    client, root, source, data = live_chain
    before = files(root), files(source), files(data)
    response = client.post(f"/jobs/{root.name}/cnn-temporal-semantics/validate")
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["status"] == "semantics_verified", report
    assert report["schema_version"] == "1.1"
    assert report["check_scope"] == "feature_source_model_and_optimizer"
    assert {"model_and_optimizer_payload", "selected_model_binding"} <= set(report["checks"])
    assert "model_and_optimizer_payload" not in report["pending_checks"]
    assert {"actual_recovery", "onnx_prediction_parity", "reverse_references"} <= set(report["pending_checks"])
    assert report["model_identity"] == json.loads((root / "cnn_temporal_delivery.json").read_bytes())["model_identity"]
    assert not report["training_performed"] and not report["cleanup_allowed"]
    assert (files(root), files(source), files(data)) == before


@pytest.mark.parametrize("fault", ["adam_nan", "adam_negative", "adam_step", "adam_shape", "adam_dtype",
    "adam_missing", "adam_group", "model_nan", "model_missing", "model_shape", "best_nan",
    "frozen_weight", "normalization", "rng", "sampler", "history", "best_epoch", "context", "envelope"])
def test_rehashed_corrupt_checkpoint_is_rejected_without_updates(live_chain, fault):
    client, root, source, data = live_chain
    manifest_path = next((root / "cnn_temporal_training").glob("*-resume.json"))
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw)
    path = manifest_path.parent / manifest["checkpoint_file"]
    raw = path.read_bytes()
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    training = payload["training"]
    optimizer = training["optimizer_state_dict"]
    state = next(iter(optimizer["state"].values()))
    model = training["model_state_dict"]
    key = next(k for k in model if k.startswith("network.") and k.endswith("weight_ih_l0"))
    if fault == "adam_nan":
        state["exp_avg"].fill_(float("nan"))
    elif fault == "adam_negative":
        state["exp_avg_sq"].fill_(-1)
    elif fault == "adam_step":
        state["step"].add_(1)
    elif fault == "adam_shape":
        state["exp_avg"] = state["exp_avg"].flatten()[:1]
    elif fault == "adam_dtype":
        state["exp_avg"] = state["exp_avg"].double()
    elif fault == "adam_missing":
        optimizer["state"].pop(next(iter(optimizer["state"])))
    elif fault == "adam_group":
        optimizer["param_groups"][0]["params"].reverse()
    elif fault == "model_nan":
        model[key].fill_(float("nan"))
    elif fault == "model_missing":
        model.pop(key)
    elif fault == "model_shape":
        model[key] = model[key].flatten()[:1]
    elif fault == "best_nan":
        training["best_state_dict"][key].fill_(float("nan"))
    elif fault == "frozen_weight":
        key = next(k for k in model if k.startswith("encoder.") and k.endswith("weight"))
        model[key].add_(1)
        training["best_state_dict"][key].add_(1)
    elif fault == "normalization":
        model["network.output_std"].mul_(2)
    elif fault == "rng":
        training["torch_rng_state"] = torch.zeros(1, dtype=torch.uint8)
    elif fault == "sampler":
        training["sampler_state"] = torch.Generator().manual_seed(99).get_state()
    elif fault == "history":
        training["history"][0]["val_loss"] = float("nan")
    elif fault == "best_epoch":
        training["best_epoch"] = 0
    elif fault == "context":
        training["context"]["budget"]["lr"] *= 2
    else:
        payload["completed_epoch"] = 0
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    changed = buffer.getvalue()
    try:
        path.write_bytes(changed)
        manifest.update(size_bytes=len(changed), sha256=hashlib.sha256(changed).hexdigest())
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        before = files(root), files(source), files(data)
        endpoint = f"/jobs/{root.name}"
        public = client.get(endpoint).json()
        assert client.post(endpoint + "/cnn-temporal-artifacts/validate").json()["status"] == "files_verified"
        response = client.post(endpoint + "/cnn-temporal-semantics/validate")
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["status"] == "invalid", report
        assert report["issues"][0]["code"] == "SEMANTICS_INVALID"
        assert not report["training_performed"] and not report["cleanup_allowed"]
        assert (files(root), files(source), files(data)) == before
        assert client.get(endpoint).json() == public
    finally:
        path.write_bytes(raw)
        manifest_path.write_bytes(manifest_raw)


@pytest.mark.parametrize("fault", ["selected_weight", "selected_dtype", "native_context", "native_identity", "report_history"])
def test_rehashed_delivery_must_match_validated_selection(live_chain, fault):
    client, root, source, data = live_chain
    def transform(raw):
        if fault == "report_history":
            report = json.loads(raw)
            report["training"]["history"][0]["train_loss"] += 1
            return json.dumps(report).encode()
        payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if fault.startswith("selected_"):
            key = next(k for k in payload["state_dict"] if k.startswith("network.") and k.endswith("weight_ih_l0"))
            if fault == "selected_weight":
                payload["state_dict"][key].add_(1)
            else:
                payload["state_dict"][key] = payload["state_dict"][key].double()
        elif fault == "native_context":
            payload["training_context"]["budget"]["lr"] *= 2
        else:
            payload["model_identity"] = "0" * 64
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        return buffer.getvalue()
    with replaced_delivery(root, "report.json" if fault == "report_history" else "model.pt", transform):
        assert_invalid_unchanged(client, root, source, data)


def test_stage_model_reference_cannot_disagree_with_validated_selection(live_chain):
    client, root, source, data = live_chain
    path = next(p for p in (root / "stages").glob("*.json")
                if json.loads(p.read_bytes())["component"] == "LSTMBlackbox")
    raw = path.read_bytes()
    stage = json.loads(raw)
    stage["output_artifacts"]["predictions"]["metadata"]["model_identity"] = "0" * 64
    try:
        path.write_text(json.dumps(stage), encoding="utf-8")
        assert_invalid_unchanged(client, root, source, data)
    finally:
        path.write_bytes(raw)
