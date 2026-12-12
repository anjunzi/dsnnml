"""Actual checkpoint publication faults must not become a parent fallback."""

import os
import subprocess
from types import SimpleNamespace

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml._paths import plain_path
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.temporal_checkpoint_validation import inspect_worker_body, inspection_body
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_checkpoint_provenance import destination
from tests.service.test_temporal_checkpoint_validation import completed
from tests.service.test_temporal_field_execution import run


@pytest.mark.parametrize("window", ["generation_replace", "manifest_replace"])
@pytest.mark.parametrize("committed", [False, True])
def test_uncommitted_local_progress_cannot_silently_fall_back_to_parent(tmp_path, monkeypatch, window, committed):
    root, target = tmp_path / "source", tmp_path / "target"
    root.mkdir()
    target.mkdir()
    context = completed(root)
    observed = inspect_worker_body(inspection_body(context))
    request = destination(context, target, observed)
    source_before = snapshot(root)
    original, interrupted = os.replace, []
    progress = target / "checkpoints/in_progress"
    if committed:
        run(request)
    old_pointers = {path.name: path.read_bytes() for path in progress.glob("*-resume.json")}

    def failed_replace(source, destination, *args, **kwargs):
        path = plain_path(destination)
        if path.parent == progress and (
            window == "generation_replace" and path.suffix == ".pt"
            or window == "manifest_replace" and path.name.endswith("-resume.json")
        ):
            interrupted.append(path.name)
            raise OSError("synthetic checkpoint publication interrupted")
        return original(source, destination, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", failed_replace)
        with pytest.raises(NodeExecutionError):
            run(request)
    assert len(interrupted) == 1
    assert {path.name: path.read_bytes() for path in progress.glob("*-resume.json")} == old_pointers
    assert list(progress.glob("*.tmp"))
    if window == "manifest_replace":
        assert list(progress.glob("*.pt"))
    partial_before = snapshot(target)

    # The first interrupted attempt used real admitted state and the original
    # writer. No invented historical stamp, synthetic optimizer or model fit.
    with pytest.raises(NodeExecutionError, match="uncommitted"):
        run(request)
    assert snapshot(target) == partial_before
    assert snapshot(root) == source_before


@pytest.mark.parametrize("window", ["before_worker", "after_worker"])
def test_readonly_inspection_refuses_unreferenced_progress_files(tmp_path, monkeypatch, window):
    from dsnnml.service.pod_projection_worker import ProjectionEvaluationError
    from dsnnml.service.temporal_checkpoint_validation import inspect_temporal_checkpoint_isolated

    context = completed(tmp_path)
    pointer = next((tmp_path / "checkpoints/in_progress").glob("*-resume.json"))
    residue = pointer.with_name("." + pointer.name + ".synthetic.tmp")
    original, observed = subprocess.run, []

    def returned(command, **kwargs):
        result = original(command, **kwargs)
        if "dsnnml.service.pod_projection_worker" in " ".join(command):
            residue.write_bytes(b"synthetic partial pointer after worker")
            observed.append(snapshot(tmp_path))
        return result

    if window == "before_worker":
        residue.write_bytes(b"synthetic uncommitted pointer")
        observed.append(snapshot(tmp_path))
    with monkeypatch.context() as patch:
        if window == "after_worker":
            patch.setattr(subprocess, "run", returned)
        with pytest.raises(ProjectionEvaluationError) as error:
            inspect_temporal_checkpoint_isolated(context)
    assert error.value.code == "TEMPORAL_CHECKPOINT_INSPECTION_INVALID"
    assert len(observed) == 1 and snapshot(tmp_path) == observed[0]


def test_late_parent_residue_refuses_success_and_preserves_new_progress(tmp_path, monkeypatch):
    root, target = tmp_path / "source", tmp_path / "target"
    root.mkdir()
    target.mkdir()
    context = completed(root)
    request = destination(context, target, inspect_worker_body(inspection_body(context)))
    pointer = next((root / "checkpoints/in_progress").glob("*-resume.json"))
    residue = pointer.with_name("." + pointer.name + ".synthetic.tmp")
    original, changed = os.replace, []

    def committed(source, destination, *args, **kwargs):
        result = original(source, destination, *args, **kwargs)
        path = plain_path(destination)
        if path.parent == target / "checkpoints/in_progress" and path.name.endswith("-resume.json"):
            residue.write_bytes(b"synthetic late parent partial pointer")
            changed.append(snapshot(root))
        return result

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", committed)
        with pytest.raises(NodeExecutionError, match="uncommitted"):
            run(request)
    assert len(changed) == 1 and snapshot(root) == changed[0]
    assert list((target / "checkpoints/in_progress").glob("*-resume.json"))


def test_valid_parent_and_own_progress_preserve_unrelated_node_files(tmp_path):
    root, target = tmp_path / "source", tmp_path / "target"
    root.mkdir()
    target.mkdir()
    context = completed(root)
    request = destination(context, target, inspect_worker_body(inspection_body(context)))
    progress = target / "checkpoints/in_progress"
    progress.mkdir(parents=True)
    note = progress / "other-stage.note"
    note.write_bytes(b"unrelated node evidence")
    original = snapshot(root)
    first = run(request).output_artifacts["predicted_coefficients"].metadata["ordinary_progress"]
    second = run(request).output_artifacts["predicted_coefficients"].metadata["ordinary_progress"]
    assert first["resumed_from_epoch"] == second["resumed_from_epoch"] == 2
    assert first["resume_source_job_id"] == "source" and second["resume_source_job_id"] == "target"
    assert note.read_bytes() == b"unrelated node evidence" and snapshot(root) == original


def test_directory_observation_is_bounded_without_discarding_files(tmp_path, monkeypatch):
    root, target = tmp_path / "source", tmp_path / "target"
    root.mkdir()
    target.mkdir()
    context = completed(root)
    request = destination(context, target, inspect_worker_body(inspection_body(context)))
    original, seen = os.scandir, []
    progress = target / "checkpoints/in_progress"

    class Entries:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __iter__(self):
            return self

        def __next__(self):
            seen.append(True)
            if len(seen) > 1025:
                pytest.fail("unbounded directory enumeration")
            return SimpleNamespace(name="unrelated-stage.note")

    def scanned(path):
        return Entries() if plain_path(path) == progress else original(path)

    before, parent = snapshot(target), snapshot(root)
    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", scanned)
        with pytest.raises(NodeExecutionError, match="entry budget"):
            run(request)
    assert len(seen) == 1025 and snapshot(target) == before and snapshot(root) == parent


def test_cancel_during_directory_observation_does_not_become_corruption(tmp_path, monkeypatch):
    from dsnnml.domain.cancellation import CancellationRequested, CancellationToken

    root, target = tmp_path / "source", tmp_path / "target"
    root.mkdir()
    target.mkdir()
    context = completed(root)
    request = destination(context, target, inspect_worker_body(inspection_body(context)))
    original, requested, token = os.scandir, [], CancellationToken()
    progress = target / "checkpoints/in_progress"

    def scanned(path):
        if plain_path(path) == progress:
            requested.append(True)
            token.request("synthetic cancellation during directory inspection")
        return original(path)

    before, parent = snapshot(target), snapshot(root)
    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", scanned)
        with pytest.raises(CancellationRequested):
            run(request, token=token)
    assert requested and snapshot(target) == before and snapshot(root) == parent
