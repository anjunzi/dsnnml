"""Internal completed-stage seam; no S3/Run/stop qualification is inferred."""
import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order
import pytest

from dsnnml._paths import is_relative_to
from dsnnml.service import pod_identification_node
from dsnnml.service.node_runner import NodeRuntimeResources
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_pod_identification_order import order


def snapshot(root):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def completed(tmp_path):
    from dsnnml.service.s3_identification_recovery import context_for

    request = order(tmp_path)
    # Trusted service metadata is supplied at this internal stage boundary.
    # This does not test or fabricate public S3 approval/launch/stop evidence.
    request["s3_input_binding"] = {"contract": "internal-stage-test-only"}
    root = tmp_path / "jobs" / "source"
    root.mkdir(parents=True)
    context = replace(context_for(request), runtime=NodeRuntimeResources.from_local_workspace("source", root))
    store = StageManifestStore(root / "stages")
    store.started(context)
    result = pod_identification_node.execute_pod_identification(context)
    store.succeeded(context, result)
    return request, root, context, result


def test_completed_identification_import_preserves_model_and_rebinds_card(tmp_path, monkeypatch):
    from dsnnml.service import pod_projection_worker as worker
    from dsnnml.service.s3_identification_recovery import FIELD, prepare

    request, root, context, result = completed(tmp_path)
    original_run = worker.subprocess.run

    def no_fit(command, **kwargs):
        patched = list(command)
        patched[2] = (
            "import onnx\nimport numpy as np\n"
            "def forbidden(*a, **k):\n    raise AssertionError('stage reuse must not fit')\n"
            "np.linalg.lstsq = forbidden\nnp.linalg.solve = forbidden\n"
            "from dsnnml.service.pod_projection_worker import main\nmain()\n")
        return original_run(patched, **kwargs)

    monkeypatch.setattr(worker.subprocess, "run", no_fit)
    before = snapshot(root)
    claim = prepare(request, root.parent, "source")
    destination = root.parent / "retry"
    destination.mkdir()
    retry = replace(context, runtime=NodeRuntimeResources.from_local_workspace("retry", destination,
        metadata={"s3_identification_source_run_id": "source", FIELD: claim}))
    store = StageManifestStore(destination / "stages", restore_sources=[("source", root / "stages")])
    imported = store.restore(retry)
    assert imported is not None
    assert Path(imported.artifacts["bundle"]).read_bytes() == Path(result.artifacts["bundle"]).read_bytes()
    assert imported.output_artifacts["identification"].artifact_id == "source-identification"
    assert is_relative_to(imported.output_artifacts['identification'].local_path(), destination)
    card = json.loads(Path(imported.artifacts["card"]).read_text("utf-8"))
    assert card["job_id"] == card["subject_id"] == "retry"
    assert card["artifacts"]["reduction_bundle"] == imported.artifacts["bundle"]
    assert imported.restored_manifest["cache_origin"]["source_job_id"] == "source"
    assert prepare(request, root.parent, "retry")["identification"] == claim["identification"]
    assert snapshot(root) == before


def test_stage_claim_without_direct_source_never_falls_back(tmp_path):
    from dsnnml.service.s3_identification_recovery import FIELD

    _, root, context, _ = completed(tmp_path)
    target = root.parent / "retry"
    target.mkdir()
    retry = replace(context, runtime=NodeRuntimeResources.from_local_workspace("retry", target,
        metadata={FIELD: {"source_job_id": "source"}}))
    before = snapshot(root)
    with pytest.raises(ValueError):
        StageManifestStore(target / "stages", restore_sources=[("source", root / "stages")]).restore(retry)
    assert snapshot(root) == before


def test_resigned_card_boolean_cannot_be_replaced_by_integer(tmp_path):
    from dsnnml.service.s3_identification_recovery import prepare

    request, root, _, result = completed(tmp_path)
    card_path = Path(result.artifacts["card"])
    card = json.loads(card_path.read_text("utf-8"))
    card["training"]["basis_fitted"] = 0
    card_path.write_text(json.dumps(card), encoding="utf-8")
    path = next((root / "stages").glob("*.json"))
    manifest = json.loads(path.read_text("utf-8"))
    manifest["artifact_integrity"]["card"].update(size_bytes=card_path.stat().st_size,
        sha256=hashlib.sha256(card_path.read_bytes()).hexdigest())
    path.write_text(json.dumps(manifest), encoding="utf-8")
    before = snapshot(root)
    with pytest.raises(ValueError):
        prepare(request, root.parent, "source")
    assert snapshot(root) == before


@pytest.mark.parametrize("fault", ["missing", "bundle", "descriptor", "report", "card", "input",
                                   "envelope", "run", "external", "output_identity"])
def test_invalid_direct_stage_is_rejected_without_source_writes(tmp_path, fault):
    from dsnnml.service.s3_identification_recovery import prepare

    request, root, _, result = completed(tmp_path)
    path = next((root / "stages").glob("*.json"))
    stage = json.loads(path.read_text("utf-8"))
    if fault == "missing":
        path.unlink()  # Only the newly generated synthetic stage.
    elif fault == "bundle":
        Path(result.artifacts["bundle"]).write_bytes(b"corrupted synthetic package")
    else:
        if fault in {"report", "card"}:
            artifact = Path(result.artifacts[fault])
            content = json.loads(artifact.read_text("utf-8"))
            if fault == "report":
                content["fit"]["output_rmse"] = [42.]
            else:
                content["evaluation"]["summary"]["evaluation_trajectory_count"] = 7
            artifact.write_text(json.dumps(content), encoding="utf-8")
            stage["artifact_integrity"][fault].update(size_bytes=artifact.stat().st_size,
                sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
        elif fault == "descriptor":
            stage["outputs"]["stage_state"]["artifact_sha256"] = "0" * 64
        elif fault == "input":
            stage["inputs"]["basis"]["version"] = "other"
        elif fault == "envelope":
            stage["execution_envelope"]["node_id"] = "foreign"
        elif fault == "run":
            stage["execution_runtime"]["run_id"] = "foreign"
        elif fault == "external":
            external = tmp_path / "copied.zip"
            external.write_bytes(Path(result.artifacts["bundle"]).read_bytes())
            stage["artifacts"]["bundle"] = str(external)
        else:
            stage["output_artifacts"]["identification"]["checksum"] = "sha256:" + "0" * 64
        path.write_text(json.dumps(stage), encoding="utf-8")
    before = snapshot(root)
    with pytest.raises(ValueError):
        prepare(request, root.parent, "source")
    assert snapshot(root) == before


def test_changed_stage_after_inspection_is_not_imported(tmp_path):
    from dsnnml.service.s3_identification_recovery import FIELD, prepare

    request, root, context, _ = completed(tmp_path)
    claim = prepare(request, root.parent, "source")
    path = next((root / "stages").glob("*.json"))
    stage = json.loads(path.read_text("utf-8"))
    stage["changed_after_inspection"] = True
    path.write_text(json.dumps(stage), encoding="utf-8")
    target = root.parent / "retry"
    target.mkdir()
    retry = replace(context, runtime=NodeRuntimeResources.from_local_workspace("retry", target,
        metadata={"s3_identification_source_run_id": "source", FIELD: claim}))
    before = snapshot(root)
    with pytest.raises(ValueError, match="changed after admission"):
        StageManifestStore(target / "stages", restore_sources=[("source", root / "stages")]).restore(retry)
    assert snapshot(root) == before and not (target / "restored").exists()


def test_partial_import_retained_and_retry_uses_same_source(tmp_path, monkeypatch):
    from dsnnml.service.s3_identification_recovery import FIELD, prepare

    request, root, context, _ = completed(tmp_path)
    claim = prepare(request, root.parent, "source")
    target = root.parent / "retry"
    target.mkdir()
    retry = replace(context, runtime=NodeRuntimeResources.from_local_workspace("retry", target,
        metadata={"s3_identification_source_run_id": "source", FIELD: claim}))
    store = StageManifestStore(target / "stages", restore_sources=[("source", root / "stages")])
    before = snapshot(root)
    copy = shutil.copyfile

    def fail_card(src, dst, *args, **kwargs):
        if Path(src).name == "card.json":
            raise OSError("synthetic import failure")
        return copy(src, dst, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfile", fail_card)
        with pytest.raises(OSError, match="synthetic import failure"):
            store.restore(retry)
    retained = list((target / "restored").rglob("bundle.zip"))
    assert len(retained) == 1 and retained[0].stat().st_size > 0
    assert list((target / "stages").glob("*.json")) == []
    assert snapshot(root) == before
    imported = store.restore(retry)
    assert imported.output_artifacts["identification"].checksum == claim["identification"]["checksum"]
    assert snapshot(root) == before


@pytest.mark.parametrize("fault", ["manifest", "input"])
def test_source_changed_while_copying_cannot_commit_imported_stage(tmp_path, monkeypatch, fault):
    from dsnnml.service.s3_identification_recovery import FIELD, prepare

    request, root, context, _ = completed(tmp_path)
    claim = prepare(request, root.parent, "source")
    target = root.parent / "retry"
    target.mkdir()
    retry = replace(context, runtime=NodeRuntimeResources.from_local_workspace("retry", target,
        metadata={"s3_identification_source_run_id": "source", FIELD: claim}))
    store = StageManifestStore(target / "stages", restore_sources=[("source", root / "stages")])
    copy = shutil.copyfile
    input_path = context.inputs["training_0"].local_path()
    after_fault = None

    def change_source(src, dst, *args, **kwargs):
        nonlocal after_fault
        copied = copy(src, dst, *args, **kwargs)
        if Path(src).name == "identification.zip":
            if fault == "manifest":
                path = next((root / "stages").glob("*.json"))
                manifest = json.loads(path.read_text("utf-8"))
                manifest["changed_during_copy"] = True
                path.write_text(json.dumps(manifest), encoding="utf-8")
            else:
                input_path.write_bytes(b"changed during import")
            after_fault = snapshot(root)
        return copied

    monkeypatch.setattr(shutil, "copyfile", change_source)
    with pytest.raises(ValueError):
        store.restore(retry)
    assert list((target / "stages").glob("*.json")) == []
    assert list((target / "restored").rglob("bundle.zip"))
    assert after_fault is not None and snapshot(root) == after_fault
    if fault == "input":
        assert input_path.read_bytes() == b"changed during import"
