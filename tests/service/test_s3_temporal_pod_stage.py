"""Strict direct POD reuse at the existing same-grid node executor seam.

Internal stage observations are not Run registration or stopped-process proof.
"""
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

from dsnnml._paths import is_relative_to

import onnx  # noqa: F401 -- qualified native import order; isort: skip

import pytest

from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_field_execution import request, run, source


def prepared(tmp_path, parameters=None):
    root = tmp_path / "source"
    root.mkdir()
    data = source(root)
    node = request(root, data, "PODReducer")
    if parameters is not None:
        node = replace(node, envelope=replace(node.envelope, parameters=parameters))
    node = replace(node, runtime=replace(node.runtime, run_id="source"))
    result = run(node, observer=StageManifestStore(root / "stages"))
    target = tmp_path / "target"
    target.mkdir()
    retry = request(target, data, "PODReducer")
    if parameters is not None:
        retry = replace(retry, envelope=replace(retry.envelope, parameters=parameters))
    retry = replace(retry, runtime=replace(retry.runtime, run_id="target", metadata={
        **retry.runtime.metadata, "s3_strict_resume": True, "resume_source_run_id": "source",
    }))
    store = StageManifestStore(target / "stages", restore_sources=[("source", root / "stages")])
    return root, target, node, retry, result, store


def test_bad_direct_pod_never_falls_back_to_refitting(tmp_path):
    root, target, _, retry, result, store = prepared(tmp_path)
    result.output_artifacts["coefficients"].local_path().write_bytes(b"synthetic broken projection")
    before = snapshot(root)
    with pytest.raises(NodeExecutionError):
        run(retry, observer=store)
    assert not list((target / "temporal").rglob("*.pt"))
    assert not any(stage["status"] == "succeeded" for stage in store.list())
    assert snapshot(root) == before


def test_strict_import_does_not_reopen_manifest_as_unbounded_text(tmp_path, monkeypatch):
    root, _, _, retry, _, store = prepared(tmp_path)
    manifest = next((root / "stages").glob("*.json"))
    original = Path.open

    def opened(path, mode="r", *args, **kwargs):
        if path == manifest and mode == "r":
            raise AssertionError("strict import reopened manifest without bounded binary reading")
        return original(path, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", opened)
        result = run(retry, observer=store)
    assert result.cache_hit


@pytest.mark.parametrize("fault", ["copy_commit", "source_changed", "target_changed", "cancel"])
def test_import_failure_preserves_sources_and_partial_projection_without_refit(tmp_path, monkeypatch, fault):
    from dsnnml.domain.cancellation import CancellationRequested, CancellationToken

    root, target, _, retry, _, store = prepared(tmp_path)
    expected = [snapshot(root)]
    source_manifest = next((root / "stages").glob("*.json"))
    original_open, original_replace = Path.open, os.replace
    injected = []
    token = CancellationToken()

    def opened(path, *args, **kwargs):
        copies = list((target / "restored").rglob("checkpoint.pt")) if path == source_manifest else []
        if copies and not injected:
            injected.append(True)
            if fault == "source_changed":
                path.write_bytes(path.read_bytes() + b" ")
                expected[0] = snapshot(root)
            elif fault == "target_changed":
                copies[0].write_bytes(b"synthetic late target mutation")
            else:
                token.request("synthetic final POD import cancellation")
        return original_open(path, *args, **kwargs)

    def replaced(src, dst, *args, **kwargs):
        result = original_replace(src, dst, *args, **kwargs)
        if Path(dst).suffix == ".pt" and not injected:
            injected.append(True)
            raise OSError("synthetic interruption after projection copy commit")
        return result

    with monkeypatch.context() as patch:
        if fault == "copy_commit":
            patch.setattr(os, "replace", replaced)
        else:
            patch.setattr(Path, "open", opened)
        with pytest.raises(CancellationRequested if fault == "cancel" else NodeExecutionError):
            run(retry, observer=store, token=token)
    assert injected and list((target / "restored").rglob("checkpoint.pt"))
    assert not (target / "temporal").exists()
    assert not any(stage["status"] == "succeeded" for stage in store.list())
    assert snapshot(root) == expected[0]


@pytest.mark.parametrize("parameters", [{"n_modes": 2}, {"energy_threshold": .8}, {"energy_threshold": 1.0}])
def test_complete_direct_pod_preserves_bytes_and_root_identity_across_generations(tmp_path, parameters):
    root, target, _, retry, original, store = prepared(tmp_path, parameters)
    before = snapshot(root)
    restored = run(retry, observer=store)
    assert restored.cache_hit and not (target / "temporal").exists()
    first = original.output_artifacts["coefficients"]
    copied = restored.output_artifacts["coefficients"]
    assert copied.artifact_id == first.artifact_id and copied.checksum == first.checksum
    assert is_relative_to(copied.local_path(), target)
    assert copied.local_path().read_bytes() == first.local_path().read_bytes()
    assert store.list()[0]["cache_origin"]["source_job_id"] == "source"
    middle = snapshot(target)
    final = tmp_path / "final"
    final.mkdir()
    again = replace(retry, runtime=replace(retry.runtime, run_id="final", workspace_uri=final.as_uri(),
        metadata={**retry.runtime.metadata, "resume_source_run_id": "target"}))
    next_store = StageManifestStore(final / "stages", restore_sources=[("target", target / "stages")])
    result = run(again, observer=next_store)
    assert result.cache_hit and result.output_artifacts["coefficients"].checksum == first.checksum
    assert next_store.list()[0]["cache_origin"]["source_job_id"] == "target"
    assert not (final / "temporal").exists()
    assert snapshot(root) == before and snapshot(target) == middle


@pytest.mark.parametrize("fault", ["missing_manifest", "run", "data_version", "origin", "missing_direct", "extra_source",
                                  "status", "fingerprint", "numeric_cache_flag"])
def test_unqualified_direct_stage_is_refused_without_ancestor_fallback(tmp_path, fault):
    root, target, _, retry, _, store = prepared(tmp_path)
    manifest = next((root / "stages").glob("*.json"))
    if fault == "missing_manifest":
        manifest.unlink()
    elif fault in {"run", "origin", "status", "fingerprint", "numeric_cache_flag"}:
        value = json.loads(manifest.read_text("utf-8"))
        if fault == "run":
            value["execution_runtime"]["run_id"] = "foreign"
        elif fault == "origin":
            value["cache_origin"] = {"type": "source_job", "source_job_id": "foreign"}
        elif fault == "status":
            value["status"] = "failed"
        elif fault == "fingerprint":
            value["execution_fingerprint"] = "f" * 64
        else:
            value["cache_reusable"] = 1
        manifest.write_text(json.dumps(value), encoding="utf-8")
    elif fault == "data_version":
        ref = retry.envelope.inputs["snapshots"]
        retry = replace(retry, envelope=replace(retry.envelope, inputs={"snapshots": replace(ref, version="changed")}))
    elif fault == "missing_direct":
        store = StageManifestStore(target / "stages")
    else:
        other = tmp_path / "other/stages"
        other.mkdir(parents=True)
        store = StageManifestStore(target / "stages", restore_sources=[("source", root / "stages"), ("other", other)])
    before = snapshot(root)
    with pytest.raises(NodeExecutionError):
        run(retry, observer=store)
    assert not (target / "temporal").exists()
    assert not any(stage["status"] == "succeeded" for stage in store.list())
    assert snapshot(root) == before


def test_explicit_fresh_does_not_borrow_an_unrelated_completed_pod(tmp_path):
    root, target, _, retry, _, store = prepared(tmp_path)
    before = snapshot(root)
    retry = replace(retry, runtime=replace(retry.runtime, metadata={**retry.runtime.metadata, "resume_source_run_id": ""}))
    result = run(retry, observer=store)
    assert not result.cache_hit
    assert result.output_artifacts["coefficients"].artifact_id == "target:node-1:coefficients"
    assert (target / "temporal").exists() and not (target / "restored").exists()
    assert snapshot(root) == before


def test_imported_stage_without_direct_manifest_digest_is_not_complete_evidence(tmp_path):
    root, middle, _, retry, _, store = prepared(tmp_path)
    run(retry, observer=store)
    manifest = next((middle / "stages").glob("*.json"))
    raw = json.loads(manifest.read_text("utf-8"))
    raw["cache_origin"]["temporal_pod_stage"].pop("manifest_sha256")
    manifest.write_text(json.dumps(raw), encoding="utf-8")
    before = {path: snapshot(path) for path in (root, middle)}
    final = tmp_path / "final"
    final.mkdir()
    again = replace(retry, runtime=replace(retry.runtime, run_id="final", workspace_uri=final.as_uri(),
        metadata={**retry.runtime.metadata, "resume_source_run_id": "target"}))
    target = StageManifestStore(final / "stages", restore_sources=[("target", middle / "stages")])
    with pytest.raises(NodeExecutionError):
        run(again, observer=target)
    assert not (final / "temporal").exists()
    assert not any(stage["status"] == "succeeded" for stage in target.list())
    assert all(snapshot(path) == value for path, value in before.items())


@pytest.mark.parametrize("fault", ["basis", "mean", "energy_swap", "report", "rank", "auto_rank"])
def test_resigned_projection_requires_fitted_semantics_not_only_hashes(tmp_path, fault):
    import torch

    from dsnnml.models.reduction import PODReducer, PODReducerConfig
    from dsnnml.training.temporal_field_training import basis_identity

    root, target, _, retry, result, store = prepared(tmp_path, {"energy_threshold": .99} if fault == "auto_rank" else None)
    path = result.output_artifacts["coefficients"].local_path()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if fault == "basis":
        payload["state_dict"]["basis"].mul_(2)
    elif fault == "mean":
        payload["state_dict"]["field_mean"].add_(1)
    elif fault == "energy_swap":
        payload["state_dict"]["explained_var"] = payload["state_dict"]["explained_var"].flip(0)
    elif fault == "report":
        payload["report"]["energy_captured"] += .2
    else:
        assert payload["n_modes"] > 1, "fixture must require more than one retained mode"
        payload["n_modes"] = 1
        payload["state_dict"]["basis"] = payload["state_dict"]["basis"][:, :1].clone()
        payload["state_dict"]["explained_var"] = payload["state_dict"]["explained_var"][:1].clone()
        payload["report"].update(n_modes=1, compress_ratio=1 / 3,
                                 energy_captured=float(payload["state_dict"]["explained_var"].sum()),
                                 singular_values=payload["report"]["singular_values"][:1])
    pod = PODReducer(PODReducerConfig(3, payload["n_modes"], ["pressure"]))
    pod.load_state_dict(payload["state_dict"])
    identity = basis_identity(pod, field_variables=("pressure",), point_ids=("a", "b", "c"))
    payload["basis_identity"] = identity
    torch.save(payload, path)
    manifest = next((root / "stages").glob("*.json"))
    stage = json.loads(manifest.read_text("utf-8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    stage["artifact_integrity"]["checkpoint"].update(sha256=digest, size_bytes=path.stat().st_size)
    stage["output_artifacts"]["coefficients"]["checksum"] = "sha256:" + digest
    stage["output_artifacts"]["coefficients"]["metadata"]["basis_identity"] = identity
    stage["outputs"]["basis_identity"] = identity
    stage["outputs"]["stage_state"].update(basis_identity=identity, checksum="sha256:" + digest)
    stage["metrics"] = payload["report"]
    manifest.write_text(json.dumps(stage), encoding="utf-8")
    before = snapshot(root)
    with pytest.raises(NodeExecutionError):
        run(retry, observer=store)
    assert not (target / "temporal").exists()
    assert not any(stage["status"] == "succeeded" for stage in store.list())
    assert snapshot(root) == before
