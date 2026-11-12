"""Owned-stage orchestration only; snapshot numerical validation is stubbed.

No algorithm construction, fitting, optimizer, forward pass, GPU or API server.
"""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dsnnml.service import field_parent


@pytest.fixture
def owned(tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    parent.mkdir()
    native, model = parent / "native.pt", parent / "step.onnx"
    native.write_bytes(b"native placeholder")
    model.write_bytes(b"step model placeholder")
    records = {key: {"path": str(path), "size_bytes": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
               for key, path in (("checkpoint", native), ("onnx_step_model", model))}
    status = parent / "status.json"
    status.write_text(json.dumps({"job_id": "parent", "status": "succeeded"}))
    manifest = {"schema_version": "1.3", "component": "FieldSurrogate", "stage_id": "stage-1",
                "node_id": "surrogate", "status": "succeeded", "execution_runtime": {"run_id": "parent"},
                "execution_fingerprint": "b" * 64,
                "artifacts": {key: value["path"] for key, value in records.items()}, "artifact_integrity": records}
    stage = parent / "stages" / (hashlib.sha256(b"stage-1\0surrogate").hexdigest()[:20] + ".json")
    stage.parent.mkdir()
    stage.write_text(json.dumps(manifest))
    spec = {"parent_job_id": "parent", "checkpoint_sha256": records["checkpoint"]["sha256"],
            "model_sha256": records["onnx_step_model"]["sha256"]}
    graph = SimpleNamespace(nodes=[SimpleNamespace(component="FieldSurrogate", node_id="surrogate", parameters={})])
    fit = SimpleNamespace(config=SimpleNamespace(hidden_dims=[64, 32], seq_len=16, dropout=.1, pod_modes=2))
    read = Mock(return_value=SimpleNamespace(model=fit, evidence={"stride": 1}))
    monkeypatch.setattr(field_parent, "read_field_snapshot_details", read)
    return parent, stage, manifest, spec, graph, read


def invoke(owned):
    return field_parent.read_field_parent_stage(owned[0], owned[3], owned[4], execution_fingerprint="b" * 64)


def test_owned_stage_is_readonly(owned):
    before = {p: p.read_bytes() for p in owned[0].rglob("*") if p.is_file()}
    fit, evidence = invoke(owned)
    assert fit.config.seq_len == 16 and evidence == {"stride": 1}
    assert before == {p: p.read_bytes() for p in owned[0].rglob("*") if p.is_file()}
    assert owned[5].call_args.kwargs["sha256"] == owned[3]["checkpoint_sha256"]


@pytest.mark.parametrize("problem", ["status", "node", "fingerprint", "run", "size", "model_hash",
    "native_hash", "ambiguous", "component", "seq_len", "stride", "hidden_dims", "dropout", "n_modes", "hpo"])
def test_identity_and_structure_mismatch_rejected(owned, problem):
    parent, stage, manifest, spec, graph, _ = owned
    if problem == "status":
        (parent / "status.json").write_text(json.dumps({"job_id": "parent", "status": "failed"}))
    elif problem in {"node", "fingerprint"}:
        manifest["node_id" if problem == "node" else "execution_fingerprint"] = "wrong"
    elif problem == "run":
        manifest["execution_runtime"]["run_id"] = "other"
    elif problem == "size":
        manifest["artifact_integrity"]["checkpoint"]["size_bytes"] += 1
    elif problem in {"model_hash", "native_hash"}:
        spec["model_sha256" if problem == "model_hash" else "checkpoint_sha256"] = "0" * 64
    elif problem == "ambiguous":
        stage.with_name("other.json").write_text(json.dumps(manifest))
    elif problem == "component":
        graph.nodes[0].component = "LSTMBlackbox"
    else:
        graph.nodes[0].parameters[problem] = [8] if problem == "hidden_dims" else 3
    stage.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        invoke(owned)


def test_status_changed_during_snapshot_read_rejected(owned):
    result = owned[5].return_value

    def mutate(*args, **kwargs):
        (owned[0] / "status.json").write_text(json.dumps({"job_id": "parent", "status": "failed"}))
        return result

    owned[5].side_effect = mutate
    with pytest.raises(ValueError, match="succeeded"):
        invoke(owned)


@pytest.mark.parametrize("changed", ["model_bytes", "stage_metadata", "status_metadata", "extra_stage"])
def test_binding_rechecked_after_snapshot_read_without_repair(owned, changed):
    parent, stage, manifest, _, _, reader = owned
    result = reader.return_value
    changed_bytes = {}

    def mutate(*args, **kwargs):
        if changed == "model_bytes":
            model = parent / "step.onnx"
            model.write_bytes(b"x" * model.stat().st_size)
        elif changed == "stage_metadata":
            stage.write_text(json.dumps(dict(manifest, note="changed during read")))
        elif changed == "status_metadata":
            (parent / "status.json").write_text(json.dumps({
                "job_id": "parent", "status": "succeeded", "note": "changed during read"}))
        else:
            stage.with_name("other.json").write_text(json.dumps(manifest))
        changed_bytes.update({p: p.read_bytes() for p in parent.rglob("*") if p.is_file()})
        return result

    reader.side_effect = mutate
    with pytest.raises(ValueError):
        invoke(owned)
    assert reader.call_count == 1
    assert changed_bytes == {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}
