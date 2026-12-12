"""Original node/stage import seam; no S3/Run/stop grant is inferred."""
import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

from dsnnml._paths import is_relative_to

import onnx  # noqa: F401 -- qualified native import order; isort: skip

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.node_runner import NodeRuntimeResources
from dsnnml.service.rbf_execution import execute_rbf_lifter
from dsnnml.service.stage_manifest import StageManifestStore

ROOT = Path(__file__).resolve().parents[2]


def snapshot(root):
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in root.rglob("*") if path.is_file()}


def completed(tmp_path):
    from dsnnml.service.s3_rbf_recovery import context_for

    sample = ROOT / "sample_data/minimal_rbf_reconstruction"
    order = json.loads((sample / "production_order.local.json").read_text("utf-8"))
    data = tmp_path / "data.npz"
    data.write_bytes((sample / "rbf_reconstruction_minimal.npz").read_bytes())
    order["data_bindings"]["lifter.interpolation_data"] = ArtifactRef.from_local_file(
        "synthetic-rbf", data, kind="dataset", format="npz", metadata={"contract_id": "rbf-interpolation-v1"}).to_dict()
    order.update(order_id="synthetic-order", initialization_policy="fresh")
    order["recipe_snapshot"]["nodes"][0]["parameters"]["c"] = .3
    # Service-owned internal context only. No simulated public stop authority.
    order["s3_input_binding"] = {"contract": "internal-stage-test-only"}
    root = tmp_path / "jobs/source"
    root.mkdir(parents=True)
    context = replace(context_for(order), runtime=NodeRuntimeResources.from_local_workspace("source", root))
    store = StageManifestStore(root / "stages")
    store.started(context)
    result = execute_rbf_lifter(context)
    store.succeeded(context, result)
    return order, root, context, result


def test_direct_complete_stage_import_preserves_model_and_rebinds_new_card(tmp_path, monkeypatch):
    from dsnnml.service import pod_projection_worker as worker
    from dsnnml.service.s3_rbf_recovery import FIELD, prepare

    order, root, context, result = completed(tmp_path)
    original_run = worker.subprocess.run

    def no_fit(command, **kwargs):
        command = list(command)
        command[2] = ("import onnx\nimport torch\nfrom dsnnml.models.reduction.rbf import RBFLifter\n"
            "def forbidden(*a, **k):\n    raise AssertionError('recovery must not fit')\n"
            "RBFLifter.fit = forbidden\ntorch.linalg.solve = forbidden\n"
            "from dsnnml.service.pod_projection_worker import main\nmain()\n")
        return original_run(command, **kwargs)

    monkeypatch.setattr(worker.subprocess, "run", no_fit)
    before = snapshot(root)
    claim = prepare(order, root.parent, "source")
    destination = root.parent / "retry"
    destination.mkdir()
    retry = replace(context, runtime=NodeRuntimeResources.from_local_workspace("retry", destination,
        metadata={"s3_rbf_source_run_id": "source", FIELD: claim}))
    store = StageManifestStore(destination / "stages", restore_sources=[("source", root / "stages")])
    imported = store.restore(retry)
    assert imported is not None
    for name in ("model", "checkpoint", "report"):
        assert Path(imported.artifacts[name]).read_bytes() == Path(result.artifacts[name]).read_bytes()
    assert imported.output_artifacts["dense_field"].artifact_id == "source:lifter:dense_field"
    assert is_relative_to(imported.output_artifacts['dense_field'].local_path(), destination)
    card = json.loads(Path(imported.artifacts["base_card"]).read_text("utf-8"))
    assert card["job_id"] == card["subject_id"] == "retry"
    assert card["artifacts"]["checkpoint"] == imported.artifacts["checkpoint"]
    assert prepare(order, root.parent, "retry")["model"] == claim["model"]
    assert snapshot(root) == before


def destination(root, context, claim, *, source="source", name="retry"):
    from dsnnml.service.s3_rbf_recovery import FIELD, SOURCE

    target = root.parent / name
    target.mkdir()
    retry = replace(context, runtime=NodeRuntimeResources.from_local_workspace(name, target,
                    metadata={SOURCE: source, FIELD: claim}))
    return target, retry, StageManifestStore(target / "stages", restore_sources=[(source, root / "stages")])


@pytest.mark.parametrize("fault", ["missing", "bytes", "foreign_file", "input", "envelope", "run", "cache_bool",
    "metrics", "summary", "output_id", "output_checksum", "card", "report", "origin"])
def test_bad_direct_stage_cannot_be_used_or_rewritten(tmp_path, fault):
    from dsnnml.service.s3_rbf_recovery import prepare

    order, root, context, result = completed(tmp_path)
    path = next((root / "stages").glob("*.json"))
    stage = json.loads(path.read_text("utf-8"))
    if fault == "missing":
        path.unlink()  # This test's newly generated synthetic manifest only.
    elif fault == "bytes":
        Path(result.artifacts["model"]).write_bytes(b"invalid synthetic ONNX")
    else:
        if fault == "foreign_file":
            copied = tmp_path / "foreign.onnx"
            copied.write_bytes(Path(result.artifacts["model"]).read_bytes())
            stage["artifacts"]["model"] = str(copied)
        elif fault == "input":
            stage["inputs"]["interpolation_data"]["version"] = "other"
        elif fault == "envelope":
            stage["execution_envelope"]["node_id"] = "other"
        elif fault == "run":
            stage["execution_runtime"]["run_id"] = "other"
        elif fault == "cache_bool":
            stage["cache_reusable"] = 1
        elif fault == "metrics":
            stage["metrics"]["rmse"] *= 2
        elif fault == "summary":
            stage["outputs"]["summary"]["source_points"] += 1
        elif fault == "output_id":
            stage["output_artifacts"]["dense_field"]["artifact_id"] = "other:lifter:dense_field"
        elif fault == "output_checksum":
            stage["output_artifacts"]["dense_field"]["checksum"] = "sha256:" + "b" * 64
        elif fault in {"card", "report"}:
            key = "base_card" if fault == "card" else "report"
            artifact = Path(result.artifacts[key])
            data = json.loads(artifact.read_text("utf-8"))
            if fault == "card":
                data["training"]["fit_samples"] += 1
            else:
                data["validation"]["per_variable"]["field_1"]["rmse"] *= 2
            artifact.write_text(json.dumps(data), encoding="utf-8")
            stage["artifact_integrity"][key].update(size_bytes=artifact.stat().st_size,
                sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
        else:
            stage["cache_origin"] = {"source_job_id": "foreign", "type": "source_job"}
        path.write_text(json.dumps(stage), encoding="utf-8")
    before = snapshot(root)
    with pytest.raises(ValueError):
        prepare(order, root.parent, "source")
    assert snapshot(root) == before


@pytest.mark.parametrize("fault", ["claim_only", "wrong_claim", "source_missing", "two_sources", "changed_after_admission"])
def test_explicit_recovery_never_uses_cache_or_another_ancestor(tmp_path, fault):
    from dsnnml.service.s3_rbf_recovery import FIELD, SOURCE, prepare

    order, root, context, _ = completed(tmp_path)
    claim = prepare(order, root.parent, "source")
    target, retry, store = destination(root, context, claim)
    if fault == "claim_only":
        retry.runtime.metadata.pop(SOURCE)
    elif fault == "wrong_claim":
        retry.runtime.metadata[FIELD] = {**claim, "manifest_sha256": "b" * 64}
    elif fault == "source_missing":
        store = StageManifestStore(target / "stages")
    elif fault == "two_sources":
        other = root.parent / "other/stages"
        other.mkdir(parents=True)
        store = StageManifestStore(target / "stages", restore_sources=[("source", root / "stages"), ("other", other)])
    else:
        path = next((root / "stages").glob("*.json"))
        stage = json.loads(path.read_text("utf-8"))
        stage["changed_after_admission"] = True
        path.write_text(json.dumps(stage), encoding="utf-8")
    before = snapshot(root)
    with pytest.raises(ValueError):
        store.restore(retry)
    assert snapshot(root) == before and not list((target / "stages").glob("*.json"))


def test_partial_import_retained_without_success_or_ancestor_fallback(tmp_path, monkeypatch):
    from dsnnml.service.s3_rbf_recovery import prepare

    order, root, context, _ = completed(tmp_path)
    target, retry, store = destination(root, context, prepare(order, root.parent, "source"))
    before = snapshot(root)
    original = shutil.copyfile

    def fail_checkpoint(src, dst, *args, **kwargs):
        if Path(src).suffix == ".pt":
            raise OSError("synthetic checkpoint copy failure")
        return original(src, dst, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfile", fail_checkpoint)
        with pytest.raises(OSError, match="synthetic checkpoint"):
            store.restore(retry)
    assert list((target / "restored").rglob("base_card.json"))
    assert not list((target / "stages").glob("*.json"))
    assert snapshot(root) == before
    with pytest.raises(ValueError):
        prepare(order, root.parent, "retry")  # Partial new Run cannot borrow root.
    imported = store.restore(retry)  # Internal failed copy can retry its same explicit source.
    assert imported.output_artifacts["dense_field"].checksum == retry.runtime.metadata["s3_rbf_stage_claim"]["model"]["checksum"]
    assert snapshot(root) == before


@pytest.mark.parametrize("fault", ["manifest", "input", "copied_checkpoint"])
def test_copy_time_mutation_refuses_success_manifest(tmp_path, monkeypatch, fault):
    from dsnnml.service.s3_rbf_recovery import prepare

    order, root, context, _ = completed(tmp_path)
    target, retry, store = destination(root, context, prepare(order, root.parent, "source"))
    original = shutil.copyfile

    def changed(src, dst, *args, **kwargs):
        result = original(src, dst, *args, **kwargs)
        if Path(src).name == "report.json":
            if fault == "manifest":
                path = next((root / "stages").glob("*.json"))
                stage = json.loads(path.read_text("utf-8"))
                stage["changed_during_import"] = True
                path.write_text(json.dumps(stage), encoding="utf-8")
            elif fault == "input":
                context.inputs["interpolation_data"].local_path().write_bytes(b"synthetic mutation")
            else:
                checkpoint = next((target / "restored").rglob("checkpoint.pt"))
                checkpoint.write_bytes(b"synthetic bad copied checkpoint")
        return result

    monkeypatch.setattr(shutil, "copyfile", changed)
    with pytest.raises(ValueError):
        store.restore(retry)
    assert list((target / "restored").rglob("model.onnx"))
    assert not list((target / "stages").glob("*.json"))


def test_target_mutation_during_final_source_recheck_cannot_commit(tmp_path, monkeypatch):
    from dsnnml.service.s3_rbf_recovery import prepare

    order, root, context, _ = completed(tmp_path)
    target, retry, store = destination(root, context, prepare(order, root.parent, "source"))
    manifest = next((root / "stages").glob("*.json"))
    original = Path.open
    changed = []

    def opened(path, *args, **kwargs):
        copies = list((target / "restored").rglob("model.onnx")) if path == manifest else []
        if copies and not changed:
            changed.append(True)
            copies[0].write_bytes(copies[0].read_bytes() + b"synthetic late mutation")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    with pytest.raises(ValueError, match="changed"):
        store.restore(retry)
    assert changed and not list((target / "stages").glob("*.json"))


def test_third_generation_keeps_root_model_and_each_direct_source(tmp_path):
    from dsnnml.service.s3_rbf_recovery import prepare

    order, root, context, _ = completed(tmp_path)
    root_before = snapshot(root)
    first = prepare(order, root.parent, "source")
    middle, retry, store = destination(root, context, first)
    store.restore(retry)
    middle_before = snapshot(middle)
    second = prepare(order, root.parent, "retry")
    final, again, store = destination(middle, context, second, source="retry", name="third")
    imported = store.restore(again)
    last = prepare(order, root.parent, "third")
    assert last["model"] == second["model"] == first["model"]
    assert last["origin_source_job_id"] == "retry" and second["origin_source_job_id"] == "source"
    assert imported.restored_manifest["cache_origin"]["rbf_completed_stage"]["manifest_sha256"] == second["manifest_sha256"]
    assert snapshot(root) == root_before and snapshot(middle) == middle_before
    assert is_relative_to(Path(imported.artifacts['model']), final)


def test_actual_http_stage_fingerprint_matches_internal_recovery_inspector(tmp_path):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from dsnnml.service.s3_rbf_recovery import context_for, inspect_stage
    from tests.service.test_rbf_execution import _wait

    sample = ROOT / "sample_data/minimal_rbf_reconstruction"
    request = json.loads((sample / "production_order.local.json").read_text("utf-8"))
    source = request["data_bindings"]["lifter.interpolation_data"]
    source["uri"] = (sample / "rbf_reconstruction_minimal.npz").as_uri()
    source["metadata"]["contract_id"] = "rbf-interpolation-v1"
    request["recipe_snapshot"]["nodes"][0]["parameters"]["c"] = .3
    request["initialization_policy"] = "fresh"
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", max_workers=1)) as api:
        accepted = api.post("/production-orders", json=request)
        assert accepted.status_code == 202, accepted.text
        run = accepted.json()["job_id"]
        info = _wait(api, run)
        assert info["status"] == "succeeded", info.get("error")
        frozen = api.get(f"/production-orders/{info['order_id']}").json()["order"]
        stage = api.get(f"/jobs/{run}/stages").json()[0]
        # Internal inspector input only; do not persist an S3 approval or open API.
        frozen["s3_input_binding"] = {"contract": "internal-stage-test-only"}
        context = context_for(frozen)
        assert context.execution_fingerprint == stage["execution_fingerprint"]
        root = tmp_path / "jobs" / run
        before = snapshot(root)
        checked, _, _ = inspect_stage(context, root / "stages", run)
        assert checked["model"]["checksum"] == stage["output_artifacts"]["dense_field"]["checksum"]
        assert snapshot(root) == before


def test_cancellation_during_final_recheck_keeps_partial_files_without_success(tmp_path, monkeypatch):
    from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
    from dsnnml.service.s3_rbf_recovery import prepare

    order, root, context, _ = completed(tmp_path)
    before = snapshot(root)
    target, retry, store = destination(root, context, prepare(order, root.parent, "source"))
    token = CancellationToken()
    retry = replace(retry, cancellation_token=token)
    source_manifest = next((root / "stages").glob("*.json"))
    original = Path.open

    def opened(path, *args, **kwargs):
        if path == source_manifest and list((target / "restored").rglob("model.onnx")):
            token.request("synthetic cancellation during final source check")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", opened)
    with pytest.raises(CancellationRequested):
        store.restore(retry)
    assert token.is_requested and not list((target / "stages").glob("*.json"))
    assert list((target / "restored").rglob("model.onnx")) and snapshot(root) == before
