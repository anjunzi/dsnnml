"""Owned successful temporal stage reads, including imported retry artifacts."""

import copy
import hashlib
import json

import pytest
import torch

from dsnnml.domain.model_graph import ModelGraph
from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.temporal_parent import read_temporal_parent
from tests.service.test_temporal_field_api import recipe
from tests.service.test_temporal_snapshot import FP, valid_payload  # noqa: F401


def parent_fixture(tmp_path, payload, restored=False):
    parent = tmp_path / "parent"
    native = parent / ("restored/temporal/model.pt" if restored else "temporal/model.pt")
    native.parent.mkdir(parents=True)
    payload = copy.deepcopy(payload)
    payload["node_id"] = "network"
    torch.save(payload, native)
    model = parent / "onnx/blackbox_step.onnx"
    model.parent.mkdir()
    model.write_bytes(b"hash-pinned ONNX placeholder; real inference tested separately")
    (parent / "status.json").write_text(json.dumps({"job_id": "parent", "status": "succeeded"}))
    record = {"path": str(native), "size_bytes": native.stat().st_size,
              "sha256": hashlib.sha256(native.read_bytes()).hexdigest()}
    manifest = {"schema_version": "1.3", "component": "LSTMBlackbox", "stage_id": "stage-2",
                "node_id": "network", "status": "succeeded", "execution_runtime": {"run_id": "parent"},
                "execution_fingerprint": FP, "artifacts": {"checkpoint": str(native)},
                "artifact_integrity": {"checkpoint": record}, "outputs": {"stage_state": {
                    "schema_version": "1.0", "component": "LSTMBlackbox", "node_id": "network",
                    "execution_shape": "same_grid_temporal_v1", "execution_fingerprint": FP,
                    "checkpoint": str(native), "checksum": "sha256:" + record["sha256"],
                    "source_identity": payload["source_identity"], "basis_identity": payload["basis_identity"]}}}
    path = parent / "stages" / (hashlib.sha256(b"stage-2\0network").hexdigest()[:20] + ".json")
    path.parent.mkdir()
    path.write_text(json.dumps(manifest))
    spec = {"parent_job_id": "parent", "reason": "same-grid candidate",
            "checkpoint_sha256": record["sha256"], "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest()}
    graph = recipe()
    graph["nodes"][1]["parameters"]["epochs"] = 1
    return parent, path, manifest, spec, graph


@pytest.mark.parametrize("restored", [False, True])
def test_owned_parent_read_is_independent_and_readonly(tmp_path, valid_payload, restored):  # noqa: F811 (pytest fixture)
    parent, _, _, spec, graph = parent_fixture(tmp_path, valid_payload, restored)
    before = {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    rng = torch.get_rng_state().clone()
    fit, evidence = read_temporal_parent(parent, spec, ModelGraph.from_dict(graph))
    assert fit.model.sequence_length == 3 and evidence["dataset_fingerprint"]["training_sha256"]
    assert torch.equal(rng, torch.get_rng_state())
    assert before == {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}


@pytest.mark.parametrize("problem", ["status", "model_hash", "native_hash", "stage_shape", "stage_node",
    "stage_fingerprint", "stage_checksum", "stage_source", "stage_basis", "stage_path", "ambiguous",
    "missing", "run", "size", "axes", "sequence", "stride", "hidden", "dropout", "rank", "split", "epochs"])
def test_parent_mismatch_rejected(tmp_path, valid_payload, problem):  # noqa: F811 (pytest fixture)
    parent, path, manifest, spec, graph = parent_fixture(tmp_path, valid_payload)
    state = manifest["outputs"]["stage_state"]
    if problem == "status":
        (parent / "status.json").write_text(json.dumps({"job_id": "parent", "status": "failed"}))
    elif problem in {"model_hash", "native_hash"}:
        spec["model_sha256" if problem == "model_hash" else "checkpoint_sha256"] = "0" * 64
    elif problem.startswith("stage_"):
        key = {"shape": "execution_shape", "node": "node_id", "fingerprint": "execution_fingerprint",
               "checksum": "checksum", "source": "source_identity", "basis": "basis_identity", "path": "checkpoint"}
        state[key[problem[6:]]] = "wrong"
    elif problem == "ambiguous":
        path.with_name("extra.json").write_text(json.dumps(manifest))
    elif problem == "missing":
        manifest["component"] = "PODReducer"
    elif problem == "run":
        manifest["execution_runtime"]["run_id"] = "other"
    elif problem == "size":
        manifest["artifact_integrity"]["checkpoint"]["size_bytes"] += 1
    elif problem == "axes":
        graph["metadata"]["temporal_data"]["point_ids"].reverse()
    elif problem in {"sequence", "stride", "split"}:
        key = {"sequence": "sequence_length", "stride": "stride", "split": "train_fraction"}[problem]
        graph["metadata"]["temporal_data"][key] = 0.6 if problem == "split" else 2
    elif problem == "rank":
        graph["nodes"][0]["parameters"]["n_modes"] = 1
    else:
        key = "hidden_dims" if problem == "hidden" else problem
        graph["nodes"][1]["parameters"][key] = [8] if problem == "hidden" else 0.2 if problem == "dropout" else 2
    path.write_text(json.dumps(manifest))
    with pytest.raises((ValueError, CandidateParentError)):
        read_temporal_parent(parent, spec, ModelGraph.from_dict(graph))
