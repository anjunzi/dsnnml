"""Pinned GNN reads must follow owned manifests, never a loose-file fallback."""

import hashlib
import io
import json
import pickle
import zipfile

import pytest
import torch

from dsnnml.service import parent_snapshot
from dsnnml.service.candidate_parent import CandidateParentError
from tests.service.test_gnn_snapshot import fixture


def parent_fixture(tmp_path, restored=False, aggregator="sage"):
    parent = tmp_path / "parent"
    _, _, original, _ = fixture(parent, aggregator)
    native = parent / ("restored/graph/native_snapshot.pt" if restored else "gnn/gnn_field.pt")
    native.parent.mkdir(parents=True)
    original.rename(native)
    model = parent / "onnx/blackbox_step.onnx"
    model.parent.mkdir()
    model.write_bytes(b"ONNX hash pin; inference is validated separately")
    (parent / "status.json").write_text(json.dumps({"job_id": "parent", "status": "succeeded"}))
    manifest = {"schema_version": "1.3", "component": "GNNTopologyModel", "stage_id": "graph",
                "node_id": "network", "status": "succeeded", "execution_runtime": {"run_id": "parent"},
                "artifacts": {"native_snapshot": str(native)},
                "artifact_integrity": {"native_snapshot": {"path": str(native), "size_bytes": native.stat().st_size,
                                                           "sha256": hashlib.sha256(native.read_bytes()).hexdigest()}}}
    path = parent / "stages" / (hashlib.sha256(b"graph\0network").hexdigest()[:20] + ".json")
    path.parent.mkdir()
    path.write_text(json.dumps(manifest))
    spec = {"parent_job_id": "parent", "reason": "fixed POD candidate",
            "checkpoint_sha256": manifest["artifact_integrity"]["native_snapshot"]["sha256"],
            "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest()}
    return parent, native, path, manifest, spec


@pytest.mark.parametrize("restored", [False, True])
@pytest.mark.parametrize("relative", [False, True])
def test_reader_accepts_one_owned_current_or_imported_stage(tmp_path, restored, relative):
    parent, native, path, manifest, spec = parent_fixture(tmp_path, restored)
    if relative:
        manifest["artifacts"]["native_snapshot"] = str(native.relative_to(parent))
        path.write_text(json.dumps(manifest))
    before = {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    rng = torch.get_rng_state().clone()
    result = parent_snapshot.read_pinned_snapshot(parent, spec, "GNNTopologyModel")
    assert result["component"] == "GNNTopologyModel" and result["schema_version"] == "1.0"
    assert all(value.device.type == "cpu" for value in result["state_dict"].values())
    assert torch.equal(rng, torch.get_rng_state())
    assert before == {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}


@pytest.mark.parametrize("problem", ["schema", "failed_stage", "wrong_run", "runtime_missing", "stage_identity",
                                    "filename", "ambiguous", "no_stage", "malformed", "nonobject", "no_integrity",
                                    "hash_record", "hash_pin", "size", "size_bool", "record_path", "external",
                                    "traversal", "missing_native", "native_changed", "status", "model_hash",
                                    "entry_budget", "byte_budget", "aggregate_budget"])
def test_rejected_source_is_not_decoded(tmp_path, monkeypatch, problem):
    parent, native, path, manifest, spec = parent_fixture(tmp_path)
    record = manifest["artifact_integrity"]["native_snapshot"]
    if problem == "schema":
        manifest["schema_version"] = "1.2"
    elif problem == "failed_stage":
        manifest["status"] = "failed"
    elif problem == "wrong_run":
        manifest["execution_runtime"]["run_id"] = "source"
    elif problem == "runtime_missing":
        manifest.pop("execution_runtime")
    elif problem == "stage_identity":
        manifest["node_id"] = "another"
    elif problem == "filename":
        path.rename(path.with_name("wrong.json"))
    elif problem == "ambiguous":
        path.with_name("duplicate.json").write_text(json.dumps(manifest))
    elif problem == "no_stage":
        manifest["component"] = "PODReducer"
    elif problem == "malformed":
        path.write_text("{")
    elif problem == "nonobject":
        path.write_text("[]")
    elif problem == "no_integrity":
        manifest.pop("artifact_integrity")
    elif problem == "hash_record":
        record["sha256"] = "0" * 64
    elif problem == "hash_pin":
        spec["checkpoint_sha256"] = "0" * 64
    elif problem == "size":
        record["size_bytes"] += 1
    elif problem == "size_bool":
        record["size_bytes"] = True
    elif problem == "record_path":
        record["path"] = str(parent / "another.pt")
    elif problem == "external":
        external = tmp_path / "external.pt"
        external.write_bytes(native.read_bytes())
        manifest["artifacts"]["native_snapshot"] = record["path"] = str(external)
    elif problem == "traversal":
        manifest["artifacts"]["native_snapshot"] = "gnn/../gnn/gnn_field.pt"
    elif problem == "missing_native":
        native.unlink()
    elif problem == "native_changed":
        native.write_bytes(b"x" * native.stat().st_size)
    elif problem == "status":
        (parent / "status.json").write_text(json.dumps({"job_id": "parent", "status": "failed"}))
    elif problem == "model_hash":
        spec["model_sha256"] = "0" * 64
    elif problem == "entry_budget":
        monkeypatch.setattr(parent_snapshot, "MAX_STAGE_ENTRIES", 1)
        path.with_name("extra.tmp").write_text("x")
    elif problem == "byte_budget":
        monkeypatch.setattr(parent_snapshot, "MAX_STAGE_MANIFEST_BYTES", 10)
    else:
        path.with_name("pod.json").write_text(json.dumps({"component": "PODReducer"}))
        monkeypatch.setattr(parent_snapshot, "MAX_STAGE_MANIFEST_BYTES", len(json.dumps(manifest)) + 1)
    if problem not in {"filename", "malformed", "nonobject"}:
        path.write_text(json.dumps(manifest))
    monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("rejected parent decoded"))
    with pytest.raises((ValueError, CandidateParentError)):
        parent_snapshot.read_pinned_snapshot(parent, spec, "GNNTopologyModel")


@pytest.mark.parametrize("problem", ["expanded", "unsafe_object"])
def test_native_decoder_keeps_shared_budgets_and_restricted_loading(tmp_path, monkeypatch, problem):
    parent, native, path, manifest, spec = parent_fixture(tmp_path)
    if problem == "expanded":
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("large", b"0" * 8192)
        native.write_bytes(output.getvalue())
        monkeypatch.setattr(parent_snapshot, "MAX_SNAPSHOT_BYTES", 512)
        monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("expanded archive decoded"))
    else:
        torch.save({"unsafe": object()}, native)
    record = manifest["artifact_integrity"]["native_snapshot"]
    record["size_bytes"] = native.stat().st_size
    spec["checkpoint_sha256"] = record["sha256"] = hashlib.sha256(native.read_bytes()).hexdigest()
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError if problem == "expanded" else pickle.UnpicklingError):
        parent_snapshot.read_pinned_snapshot(parent, spec, "GNNTopologyModel")
