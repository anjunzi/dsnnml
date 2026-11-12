"""Pinned Joint parent preparation without public candidate admission."""

import hashlib
import json
from copy import deepcopy

import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.joint_incremental import validate_frozen_joint_recipe
from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.joint_parent import read_joint_parent
from tests.service.test_joint_snapshot import FP, joint_case  # noqa: F401
from tests.service.test_joint_training_contract import graph


def fixture_files(tmp_path, payload, restored=False):
    parent = tmp_path / "parent"
    native = parent / ("restored/joint/joint.pt" if restored else "joint/joint.pt")
    native.parent.mkdir(parents=True)
    torch.save(payload, native)
    model = native.with_name("joint.onnx")
    model.write_bytes(b"pinned ONNX placeholder; real ONNX is covered by the isolated Worker test")
    records = {key: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size} for key, path in (("checkpoint", native), ("model", model))}
    spec = {"parent_job_id": "parent", "reason": "joint inheritance",
        "checkpoint_sha256": records["checkpoint"]["sha256"], "model_sha256": records["model"]["sha256"]}
    original = graph()
    (parent / "order.json").write_text(json.dumps({"recipe_snapshot": original}), encoding="utf-8")
    (parent / "status.json").write_text(json.dumps({"job_id": "parent", "status": "succeeded"}), encoding="utf-8")
    ref = ArtifactRef.from_local_file("parent:joint:predictions", model, format="onnx", kind="model",
        metadata={"execution_shape": "joint_temporal_v1", "node_id": "joint", "execution_fingerprint": FP,
            "source_identity": payload["source_identity"], "basis_identity": payload["basis_identity"]})
    manifest = {"schema_version": "1.3", "component": "JointTemporalField", "stage_id": "joint",
        "node_id": "joint", "status": "succeeded", "execution_runtime": {"run_id": "parent"},
        "execution_fingerprint": FP, "artifacts": {"checkpoint": str(native), "model": str(model)},
        "artifact_integrity": records, "output_artifacts": {"predictions": ref.to_dict()}}
    path = parent / "stages" / (hashlib.sha256(b"joint\0joint").hexdigest()[:20] + ".json")
    path.parent.mkdir()
    path.write_text(json.dumps(manifest), encoding="utf-8")
    candidate = deepcopy(original)
    candidate["nodes"][0]["parameters"].update(epochs=3, batch_size=2, lr=.002, seed=9, incremental=spec)
    return parent, path, manifest, candidate


def file_bytes(root):
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("restored", [False, True])
def test_owned_joint_parent_read_is_independent_and_readonly(tmp_path, joint_case, monkeypatch, restored):  # noqa: F811
    parent, _, _, candidate = fixture_files(tmp_path, joint_case[2], restored)
    before, original, rng = file_bytes(parent), deepcopy(candidate), torch.get_rng_state().clone()
    monkeypatch.setattr(type(joint_case[1].model.pod), "fit", lambda *a, **k: pytest.fail("POD fit"))
    monkeypatch.setattr(torch.optim.Adam, "__init__", lambda *a, **k: pytest.fail("optimizer construction"))
    prepared = read_joint_parent(tmp_path / "candidate", candidate)
    assert prepared.budget == {"epochs": 3, "batch_size": 2, "lr": .002, "seed": 9}
    assert len(prepared.identity) == 64 and prepared.evidence == joint_case[2]["training_evidence"]
    assert prepared.incremental == candidate["nodes"][0]["parameters"]["incremental"]
    for key, value in prepared.fit.model.state_dict().items():
        assert value.data_ptr() != joint_case[2]["state_dict"][key].data_ptr()
        assert torch.equal(value, joint_case[2]["state_dict"][key])
    assert before == file_bytes(parent) and candidate == original
    assert torch.equal(rng, torch.get_rng_state()) and not (tmp_path / "candidate").exists()


@pytest.mark.parametrize("fault", ["failed", "run_id", "self", "escape", "native_hash", "model_hash",
    "native_bytes", "model_bytes", "missing_native", "missing_stage", "ambiguous", "stage_status",
    "stage_run", "stage_node", "stage_fp", "native_size", "model_size", "external_path",
    "prediction_port", "prediction_path", "prediction_remote", "prediction_hash", "prediction_shape", "prediction_source",
    "prediction_basis", "prediction_node", "prediction_fp", "saved_axes", "saved_window", "saved_stride",
    "saved_split", "saved_hidden", "saved_decoder", "saved_dropout", "saved_rank", "saved_epochs"])
def test_joint_parent_mismatches_fail_closed(tmp_path, joint_case, fault):  # noqa: F811
    parent, path, manifest, candidate = fixture_files(tmp_path, joint_case[2])
    spec = candidate["nodes"][0]["parameters"]["incremental"]
    workspace = tmp_path / "candidate"
    if fault in {"failed", "run_id"}:
        (parent / "status.json").write_text(json.dumps({"job_id": "other" if fault == "run_id" else "parent",
            "status": "failed" if fault == "failed" else "succeeded"}), encoding="utf-8")
    elif fault == "self":
        workspace = parent
    elif fault == "escape":
        spec["parent_job_id"] = "../parent"
    elif fault in {"native_hash", "model_hash"}:
        spec["checkpoint_sha256" if fault == "native_hash" else "model_sha256"] = "0" * 64
    elif fault in {"native_bytes", "model_bytes", "missing_native"}:
        from pathlib import Path

        target = Path(manifest["artifacts"]["model" if fault == "model_bytes" else "checkpoint"])
        if fault == "missing_native":
            target.unlink()
        else:
            target.write_bytes(b"changed bytes")
    elif fault == "missing_stage":
        manifest["component"] = "LSTMBlackbox"
    elif fault == "ambiguous":
        path.with_name("extra.json").write_text(json.dumps(manifest), encoding="utf-8")
    elif fault == "stage_status":
        manifest["status"] = "failed"
    elif fault == "stage_run":
        manifest["execution_runtime"]["run_id"] = "other"
    elif fault == "stage_node":
        manifest["node_id"] = "other"
    elif fault == "stage_fp":
        manifest["execution_fingerprint"] = "b" * 64
    elif fault in {"native_size", "model_size"}:
        manifest["artifact_integrity"]["checkpoint" if fault == "native_size" else "model"]["size_bytes"] += 1
    elif fault == "external_path":
        from pathlib import Path

        external = tmp_path / "foreign.pt"
        external.write_bytes(Path(manifest["artifacts"]["checkpoint"]).read_bytes())
        manifest["artifacts"]["checkpoint"] = str(external)
        manifest["artifact_integrity"]["checkpoint"]["path"] = str(external)
    elif fault.startswith("prediction_"):
        ref = manifest["output_artifacts"]["predictions"]
        if fault == "prediction_port":
            manifest["output_artifacts"] = {"other": ref}
        elif fault == "prediction_path":
            ref["uri"] = (parent / "other.onnx").as_uri()
        elif fault == "prediction_remote":
            ref["uri"] = "https://example.invalid/model.onnx"
        elif fault == "prediction_hash":
            ref["checksum"] = "sha256:" + "0" * 64
        else:
            key = {"shape": "execution_shape", "source": "source_identity", "basis": "basis_identity",
                "node": "node_id", "fp": "execution_fingerprint"}[fault[11:]]
            ref["metadata"][key] = "wrong"
    else:
        key, value = {"axes": ("point_ids", ["c", "b", "a"]), "window": ("sequence_length", 2),
            "stride": ("stride", 2), "split": ("train_fraction", .6), "hidden": ("hidden_dims", [5]),
            "decoder": ("decoder_hidden", 5), "dropout": ("dropout", .1), "rank": ("n_modes", 1),
            "epochs": ("epochs", 1)}[fault[6:]]
        saved = graph()
        saved["nodes"][0]["parameters"][key] = value
        (parent / "order.json").write_text(json.dumps({"recipe_snapshot": saved}), encoding="utf-8")
        if key != "epochs":
            candidate["nodes"][0]["parameters"][key] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises((ValueError, CandidateParentError)):
        read_joint_parent(workspace, candidate)


@pytest.mark.parametrize("key,value", [("point_ids", ["c", "b", "a"]), ("hidden_dims", [8]),
    ("decoder_hidden", 5), ("n_modes", 1), ("energy_threshold", .95), ("sequence_length", 2),
    ("stride", 2), ("train_fraction", .6), ("validation_fraction", .1), ("dropout", .1)])
def test_frozen_joint_recipe_forbids_nonbudget_changes(tmp_path, joint_case, key, value):  # noqa: F811
    _, _, _, candidate = fixture_files(tmp_path, joint_case[2])
    candidate["nodes"][0]["parameters"][key] = value
    with pytest.raises(ValueError, match="freeze"):
        validate_frozen_joint_recipe(graph(), candidate)


@pytest.mark.parametrize("fault", ["epochs", "batch", "seed", "lr", "trainable", "extra", "assessment", "metadata"])
def test_internal_joint_candidate_contract_does_not_expand_public_options(tmp_path, joint_case, fault):  # noqa: F811
    _, _, _, candidate = fixture_files(tmp_path, joint_case[2])
    node = candidate["nodes"][0]
    if fault in {"epochs", "batch", "seed", "lr"}:
        key, value = {"epochs": ("epochs", 257), "batch": ("batch_size", True),
            "seed": ("seed", -1), "lr": ("lr", 2)}[fault]
        node["parameters"][key] = value
    elif fault == "trainable":
        node["trainable"] = "true"
    elif fault == "extra":
        candidate["overrides"] = {}
    elif fault == "assessment":
        node["parameters"]["incremental"]["assessment"] = {}
    else:
        candidate["metadata"] = {"unexpected": "changed"}
    with pytest.raises(ValueError):
        validate_frozen_joint_recipe(graph(), candidate)


@pytest.mark.parametrize("changed", ["status", "order", "manifest", "native", "model"])
def test_joint_parent_change_during_read_is_rejected(tmp_path, joint_case, monkeypatch, changed):  # noqa: F811
    from pathlib import Path

    from dsnnml.service import joint_parent

    parent, path, manifest, candidate = fixture_files(tmp_path, joint_case[2])
    original = joint_parent.validate_joint_snapshot

    def mutate(*args, **kwargs):
        result = original(*args, **kwargs)
        if changed in {"status", "order"}:
            target = parent / (changed + ".json")
            target.write_bytes(target.read_bytes() + b" ")
        elif changed == "manifest":
            manifest["extra"] = "changed"
            path.write_text(json.dumps(manifest), encoding="utf-8")
        else:
            target = Path(manifest["artifacts"]["checkpoint" if changed == "native" else "model"])
            target.write_bytes(target.read_bytes() + b" ")
        return result

    monkeypatch.setattr(joint_parent, "validate_joint_snapshot", mutate)
    with pytest.raises(ValueError):
        read_joint_parent(tmp_path / "candidate", candidate)


def test_joint_parent_cancellation_does_not_write(tmp_path, joint_case):  # noqa: F811
    parent, _, _, candidate = fixture_files(tmp_path, joint_case[2])
    before = file_bytes(parent)

    def cancel():
        raise RuntimeError("cancelled parent read")

    with pytest.raises(RuntimeError, match="cancelled"):
        read_joint_parent(tmp_path / "candidate", candidate, check=cancel)
    assert file_bytes(parent) == before


def test_joint_parent_preserves_read_size_limit(tmp_path, joint_case, monkeypatch):  # noqa: F811
    from dsnnml.service import joint_parent

    _, _, _, candidate = fixture_files(tmp_path, joint_case[2])
    monkeypatch.setattr(joint_parent, "MAX_SNAPSHOT_BYTES", 1)
    with pytest.raises(CandidateParentError, match="大小上限"):
        read_joint_parent(tmp_path / "candidate", candidate)
