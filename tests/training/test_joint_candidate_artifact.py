"""Minimal inherited Joint inference artifacts; not HTTP candidate admission."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import onnx  # noqa: F401 -- keep the known Windows native import order
import pytest
import torch

from dsnnml.export.torchscript import torchscript_export
from dsnnml.service.joint_snapshot import validate_joint_snapshot
from dsnnml.training.joint_candidate import fit_joint_candidate
from dsnnml.training.joint_candidate_artifact import save_joint_candidate
from dsnnml.training.joint_candidate_identity import FROZEN_NORMALIZATION, NORMALIZATION
from dsnnml.training.temporal_candidate_resume import parent_identity
from dsnnml.training.temporal_field_artifact import (
    JOINT_CANDIDATE_SCHEMA,
    _restore,
    load_temporal_field_model,
)
from tests.training.test_joint_candidate import case, same_state  # noqa: F401
from tests.training.test_temporal_candidate_artifact import candidate_data

FP = "c" * 64


@pytest.fixture(scope="module")
def artifact_case(case, tmp_path_factory):  # noqa: F811
    parent, evidence, _, _ = case
    root = tmp_path_factory.mktemp("joint-inherited-artifact")
    data = candidate_data(root, 60, .2)
    result = fit_joint_candidate(parent, evidence, data, epochs=1)
    path = root / "candidate.pt"
    digest = save_joint_candidate(result, parent, evidence, data, path, node_id="joint", execution_fingerprint=FP)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return parent, evidence, data, result, payload, path, digest


def test_candidate_roundtrip_separates_current_and_root_sources(artifact_case, monkeypatch):
    parent, evidence, data, result, payload, path, digest = artifact_case
    before, rng = deepcopy(payload), torch.get_rng_state().clone()
    monkeypatch.setattr(type(parent.model.pod), "fit", lambda *a, **k: pytest.fail("POD fit"))
    monkeypatch.setattr(torch.optim.Adam, "__init__", lambda *a, **k: pytest.fail("Adam created"))
    restored = load_temporal_field_model(path, sha256=digest, node_id="joint", execution_fingerprint=FP)
    strict = validate_joint_snapshot(payload, node_id="joint", execution_fingerprint=FP)
    assert payload["schema"] == JOINT_CANDIDATE_SCHEMA
    assert "optimizer_state_dict" not in payload and "progress" not in payload
    origin = payload["training_evidence"]["frozen_parent"]
    assert origin["parent_identity"] == parent_identity(parent, evidence)
    assert origin["pod_source_identity"] == origin["normalization_source_identity"] == parent.source_identity
    assert payload["training_evidence"]["normalization_policy"] == FROZEN_NORMALIZATION
    assert restored.source_identity != parent.source_identity
    assert origin["pod_fit_samples"] == restored.pod_report["n_snapshots"] == 28
    assert payload["training_evidence"]["window_plans"]["train"]["stop"] == 42
    assert restored.pod_report["joint"]["parameter_update_l2"] == result.parameter_update_l2
    same_state(restored.model.state_dict(), result.model.state_dict())
    same_state(strict.model.state_dict(), before["state_dict"])
    for name, tensor in strict.model.state_dict().items():
        assert tensor.data_ptr() != payload["state_dict"][name].data_ptr()
    history = torch.from_numpy(np.array(data.flat_fields[:3], copy=True)).flatten().unsqueeze(0)
    torch.testing.assert_close(restored.model(history), result.model(history), rtol=0, atol=0)
    assert torch.equal(rng, torch.get_rng_state())


def test_next_internal_generation_keeps_root_origin(artifact_case, tmp_path):
    parent, _, _, _, payload, _, _ = artifact_case
    immediate = validate_joint_snapshot(payload, node_id="joint", execution_fingerprint=FP)
    evidence = payload["training_evidence"]
    data = candidate_data(tmp_path, 80, .4)
    result = fit_joint_candidate(immediate, evidence, data, epochs=1)
    path = tmp_path / "generation2.pt"
    digest = save_joint_candidate(result, immediate, evidence, data, path, node_id="joint", execution_fingerprint=FP)
    next_payload = torch.load(path, map_location="cpu", weights_only=True)
    origin = next_payload["training_evidence"]["frozen_parent"]
    assert origin["parent_identity"] == parent_identity(immediate, evidence)
    assert origin["parent_identity"] != evidence["frozen_parent"]["parent_identity"]
    assert origin["pod_source_identity"] == origin["normalization_source_identity"] == parent.source_identity
    assert origin["pod_fit_samples"] == 28 and "frozen_parent" not in origin
    loaded = load_temporal_field_model(path, sha256=digest, node_id="joint", execution_fingerprint=FP)
    same_state(dict(loaded.model.named_buffers()), dict(parent.model.named_buffers()))
    assert loaded.source_identity not in {parent.source_identity, immediate.source_identity}


@pytest.mark.parametrize("problem", ["data", "identity", "policy", "parent_decoder", "parent_network",
    "field_scale", "coefficient_scale", "pod", "sequence", "decoder_hidden", "network_config",
    "update", "update_bool", "weights", "history", "best", "origin_count"])
def test_rejected_publication_preserves_existing_file(artifact_case, tmp_path, problem):
    original_parent, original_evidence, data, original_result, _, _, _ = artifact_case
    parent, evidence, result = deepcopy(original_parent), deepcopy(original_evidence), deepcopy(original_result)
    path = tmp_path / "candidate.pt"
    save_joint_candidate(result, parent, evidence, data, path, node_id="joint", execution_fingerprint=FP)
    before = path.read_bytes()
    if problem == "data":
        data = replace(data, snapshots=np.array(data.snapshots + 1, dtype=np.float32))
    elif problem == "identity":
        result = replace(result, parent_identity="a" * 64)
    elif problem == "policy":
        result = replace(result, normalization_policy=NORMALIZATION)
    elif problem in {"parent_decoder", "parent_network"}:
        branch = parent.model.network if problem == "parent_network" else parent.model.residual_decoder
        with torch.no_grad():
            next(branch.parameters()).add_(1)
    elif problem == "field_scale":
        result.model.field_scale.add_(1)
    elif problem == "coefficient_scale":
        result.model.network.input_std.add_(1)
    elif problem == "pod":
        result.model.pod.field_mean.add_(1)
    elif problem == "sequence":
        result.model.sequence_length += 1
    elif problem == "decoder_hidden":
        result.model.decoder_hidden += 1
    elif problem == "network_config":
        result.model.network.config.dropout = .5
    elif problem in {"update", "update_bool"}:
        result.parameter_update_l2["network"] = True if problem == "update_bool" else 99.
    elif problem == "weights":
        with torch.no_grad():
            next(result.model.residual_decoder.parameters()).add_(1)
    elif problem == "history":
        result.history[0]["val_loss"] = float("nan")
    elif problem == "best":
        result = replace(result, best_epoch=2)
    else:
        parent.pod_report["n_snapshots"] += 1
    with pytest.raises(ValueError):
        save_joint_candidate(result, parent, evidence, data, path, node_id="joint", execution_fingerprint=FP)
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["candidate.pt"]


@pytest.mark.parametrize("problem", ["missing_origin", "bad_hash", "bool_count", "report_count", "extra_origin",
    "huge_count", "fresh_policy", "ordinary_schema", "missing_evidence", "extra_progress", "field_scale",
    "decoder_nan", "decoder_shape", "missing_decoder", "source", "best", "objective", "policy_object", "schema_object"])
def test_candidate_snapshot_contract_rejects_corruption(artifact_case, problem):
    payload = deepcopy(artifact_case[4])
    evidence = payload["training_evidence"]
    if problem == "missing_origin":
        del evidence["frozen_parent"]
    elif problem == "policy_object":
        evidence["normalization_policy"] = []
    elif problem == "schema_object":
        payload["schema"] = {}
    elif problem == "bad_hash":
        evidence["frozen_parent"]["normalization_source_identity"] = "bad"
    elif problem in {"bool_count", "report_count", "huge_count"}:
        evidence["frozen_parent"]["pod_fit_samples"] = {"bool_count": True, "report_count": 42, "huge_count": 2**32}[problem]
    elif problem == "extra_origin":
        evidence["frozen_parent"]["unknown"] = 1
    elif problem == "fresh_policy":
        evidence["normalization_policy"] = NORMALIZATION
        del evidence["frozen_parent"]
    elif problem == "ordinary_schema":
        payload["schema"] = "joint-temporal-final-v1"
    elif problem == "missing_evidence":
        del payload["training_evidence"]
    elif problem == "extra_progress":
        payload["optimizer_state_dict"] = {}
    elif problem == "field_scale":
        payload["state_dict"]["field_scale"].fill_(1e-9)
    elif problem == "decoder_nan":
        payload["state_dict"]["residual_decoder.2.weight"].fill_(float("nan"))
    elif problem == "decoder_shape":
        payload["state_dict"]["residual_decoder.2.weight"] = torch.zeros(1)
    elif problem == "missing_decoder":
        del payload["state_dict"]["residual_decoder.2.weight"]
    elif problem == "source":
        payload["source_identity"] = "b" * 64
    elif problem == "best":
        payload["best_epoch"] = 2
    else:
        payload["pod_report"]["joint"]["loss"] = "coefficient_mse"
    with pytest.raises(ValueError):
        validate_joint_snapshot(payload, node_id="joint", execution_fingerprint=FP)


def test_ordinary_schema_cannot_claim_frozen_evidence(artifact_case):
    payload = deepcopy(artifact_case[4])
    payload["schema"] = "joint-temporal-final-v1"
    with pytest.raises(ValueError, match="schema"):
        _restore(payload, node_id="joint", execution_fingerprint=FP)


def test_atomic_publish_failure_preserves_target(artifact_case, tmp_path, monkeypatch):
    from dsnnml.training import temporal_field_artifact

    parent, evidence, data, result, _, _, _ = artifact_case
    path = tmp_path / "candidate.pt"
    save_joint_candidate(result, parent, evidence, data, path, node_id="joint", execution_fingerprint=FP)
    before = path.read_bytes()

    def fail(*args):
        raise OSError("injected replace failure")

    monkeypatch.setattr(temporal_field_artifact.os, "replace", fail)
    with pytest.raises(OSError, match="injected"):
        save_joint_candidate(result, parent, evidence, data, path, node_id="joint", execution_fingerprint=FP)
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["candidate.pt"]


def test_digest_checked_before_decode(artifact_case):
    with pytest.raises(ValueError, match="digest"):
        load_temporal_field_model(artifact_case[5], sha256="0" * 64, node_id="joint", execution_fingerprint=FP)


def test_service_parent_reader_rejects_candidate_snapshot_in_ordinary_order(artifact_case, tmp_path):
    from dsnnml.service.joint_parent import read_joint_parent
    from tests.service.test_joint_parent import fixture_files
    from tests.service.test_joint_snapshot import FP as parent_fp

    payload = deepcopy(artifact_case[4])
    payload["execution_fingerprint"] = parent_fp
    _, _, _, candidate = fixture_files(tmp_path, payload)
    with pytest.raises(ValueError, match="schema must match"):
        read_joint_parent(tmp_path / "child", candidate)
    assert not (tmp_path / "child").exists()


def test_reloaded_candidate_onnx_matches_native(artifact_case, tmp_path):
    import onnxruntime as ort

    data, path, digest = artifact_case[2], artifact_case[5], artifact_case[6]
    fit = load_temporal_field_model(path, sha256=digest, node_id="joint", execution_fingerprint=FP)
    output = tmp_path / "candidate.onnx"
    width = fit.model.sequence_length * fit.model.field_dim
    torchscript_export(fit.model, torch.zeros(1, width), str(output), opset_version=17,
        input_names=["history"], output_names=["next_field"],
        dynamic_axes={"history": {0: "batch"}, "next_field": {0: "batch"}})
    onnx.checker.check_model(onnx.load(str(output)))
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    for count in (1, 3):
        histories = np.stack([data.flat_fields[window].reshape(-1)
                              for window, _ in list(data.plans["test"])[:count]])
        with torch.no_grad():
            expected = fit.model(torch.from_numpy(histories)).numpy()
        actual = session.run(None, {"history": histories})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("mutation", ["report", "extra", "dtype"])
def test_general_loader_applies_strict_candidate_validation(artifact_case, tmp_path, mutation):
    import hashlib

    payload = deepcopy(artifact_case[4])
    if mutation == "report":
        payload["pod_report"]["n_snapshots"] += 1
    elif mutation == "extra":
        payload["progress"] = {}
    else:
        payload["state_dict"]["residual_decoder.2.weight"] = payload["state_dict"]["residual_decoder.2.weight"].double()
    path = tmp_path / "wrong.pt"
    torch.save(payload, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        load_temporal_field_model(path, sha256=digest, node_id="joint", execution_fingerprint=FP)
