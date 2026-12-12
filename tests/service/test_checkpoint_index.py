from __future__ import annotations

import hashlib
import json
import os

import pytest

from dsnnml._paths import io_path
from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.service.job_manager import JobManager
from dsnnml.training.resume_checkpoint import RunCheckpointStore


@pytest.mark.parametrize("root_length", [245, 280])
def test_long_root_checkpoint_index_opens_and_reopens_without_changing_identity(tmp_path, root_length):
    root = tmp_path / ("x" * max(1, root_length - len(str(tmp_path)) - 1))
    assert len(str(root / "checkpoint_index.sqlite3")) > 260
    index = CheckpointIndex(root)
    assert index.jobs_root == root.resolve()
    assert index.db_path == root.resolve() / "checkpoint_index.sqlite3"
    assert io_path(index.db_path).is_file()
    assert index.count() == index.epoch_count() == 0
    reopened = CheckpointIndex(root)
    assert reopened.db_path == index.db_path
    assert reopened.count() == reopened.epoch_count() == 0


def _manifest(checkpoint, *, fingerprint="a" * 64):
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    return {
        "schema_version": "1.3",
        "status": "succeeded",
        "cache_reusable": True,
        "component": "PODReducer",
        "node_id": "pod",
        "execution_fingerprint": fingerprint,
        "finished_at": "2026-09-07T00:00:00Z",
        "artifacts": {"checkpoint": str(checkpoint)},
        "artifact_integrity": {
            "checkpoint": {
                "path": str(checkpoint),
                "size_bytes": checkpoint.stat().st_size,
                "sha256": digest,
            }
        },
        "outputs": {
            "stage_state": {
                "schema_version": "1.0",
                "component": "PODReducer",
                "checkpoint_sha256": digest,
            }
        },
    }


def test_rebuild_indexes_existing_reusable_manifests(tmp_path):
    jobs_root = tmp_path / "jobs"
    stages = jobs_root / "source" / "stages"
    stages.mkdir(parents=True)
    checkpoint = jobs_root / "source" / "checkpoints" / "pod.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"pod")
    manifest_path = stages / "pod.json"
    manifest_path.write_text(
        json.dumps(_manifest(checkpoint)),
        encoding="utf-8",
    )
    index = CheckpointIndex(jobs_root)

    assert index.rebuild() == 1
    candidates = index.candidates(
        component="PODReducer",
        node_id="pod",
        execution_fingerprint="a" * 64,
    )
    assert len(candidates) == 1
    assert candidates[0].source_job_id == "source"
    assert candidates[0].manifest_path == manifest_path.resolve()


def test_index_rejects_non_reusable_and_external_manifests(tmp_path):
    jobs_root = tmp_path / "jobs"
    stages = jobs_root / "source" / "stages"
    stages.mkdir(parents=True)
    checkpoint = jobs_root / "source" / "checkpoints" / "pod.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"pod")
    manifest_path = stages / "pod.json"
    manifest_path.write_text("{}", encoding="utf-8")
    index = CheckpointIndex(jobs_root)
    manifest = _manifest(checkpoint)

    failed = dict(manifest, status="failed")
    assert index.register(manifest_path, failed) is False
    external = tmp_path / "external.json"
    external.write_text("{}", encoding="utf-8")
    assert index.register(external, manifest) is False
    assert index.count() == 0


def test_rebuild_skips_non_utf8_stage_and_epoch_manifests(tmp_path):
    jobs_root = tmp_path / "jobs"
    for relative in ("broken/stages/pod.json", "broken/checkpoints/in_progress/cnn-resume.json"):
        path = jobs_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\xff\xfeinvalid-utf8")
    valid = RunCheckpointStore(
        jobs_root / "valid" / "checkpoints" / "in_progress",
        component="CNNFieldEncoder", node_id="cnn", execution_fingerprint="c" * 64,
    )
    valid.save({"value": 1}, completed_epoch=1)
    index = CheckpointIndex(jobs_root)

    assert index.rebuild() == 1
    assert index.epoch_count() == 1
    assert index.count() == 0
    assert index.epoch_candidates(
        component="CNNFieldEncoder", node_id="cnn", execution_fingerprint="c" * 64,
    )[0].source_job_id == "valid"


@pytest.mark.parametrize("component", ["LSTMBlackbox", "CNNFieldEncoder"])
def test_rebuild_indexes_existing_epoch_manifest(tmp_path, component):
    jobs_root = tmp_path / "jobs"
    store = RunCheckpointStore(
        jobs_root / "failed" / "checkpoints" / "in_progress",
        component=component,
        node_id="network",
        execution_fingerprint="e" * 64,
    )
    store.save({"value": 3}, completed_epoch=3)
    index = CheckpointIndex(jobs_root)

    assert index.rebuild() == 1
    candidates = index.epoch_candidates(
        component=component,
        node_id="network",
        execution_fingerprint="e" * 64,
    )
    assert len(candidates) == 1
    assert candidates[0].source_job_id == "failed"
    assert candidates[0].completed_epoch == 3

    # Index identities never mix algorithm components, nodes or graph versions.
    for identity in (
        {"component": "unrelated", "node_id": "network", "execution_fingerprint": "e" * 64},
        {"component": component, "node_id": "other", "execution_fingerprint": "e" * 64},
        {"component": component, "node_id": "network", "execution_fingerprint": "f" * 64},
    ):
        assert index.epoch_candidates(**identity) == []


def _epoch_store(jobs_root, run_id, epoch, *, fingerprint="f" * 64):
    index = CheckpointIndex(jobs_root)
    store = RunCheckpointStore(
        jobs_root / run_id / "checkpoints" / "in_progress",
        component="LSTMBlackbox",
        node_id="network",
        execution_fingerprint=fingerprint,
        run_id=run_id,
        checkpoint_index=index,
    )
    checkpoint = store.save({"value": epoch}, completed_epoch=epoch)
    old_timestamp = 946684800
    os.utime(io_path(store.manifest_path), (old_timestamp, old_timestamp))
    os.utime(io_path(checkpoint), (old_timestamp, old_timestamp))
    return store, checkpoint


def test_epoch_retention_removes_only_old_overflow_and_keeps_protected(tmp_path):
    jobs_root = tmp_path / "jobs"
    stores = {}
    checkpoints = {}
    for epoch in range(1, 6):
        run_id = f"run-{epoch}"
        stores[epoch], checkpoints[epoch] = _epoch_store(
            jobs_root,
            run_id,
            epoch,
        )
    reclaimed_size = io_path(checkpoints[2]).stat().st_size + io_path(checkpoints[3]).stat().st_size
    index = CheckpointIndex(jobs_root)

    report = index.prune_epochs(
        max_candidates_per_identity=2,
        max_age_days=30,
        protected_job_ids={"run-1"},
    )

    assert report.to_dict() == {
        "rows_scanned": 5,
        "rows_removed": 2,
        "manifests_removed": 2,
        "checkpoint_files_removed": 2,
        "bytes_reclaimed": reclaimed_size,
    }
    assert index.epoch_count() == 3
    assert io_path(stores[1].manifest_path).exists()
    assert io_path(stores[4].manifest_path).exists()
    assert io_path(stores[5].manifest_path).exists()
    assert not io_path(stores[2].manifest_path).exists()
    assert not io_path(stores[3].manifest_path).exists()


def test_epoch_retention_does_not_delete_through_unsafe_manifest(tmp_path):
    jobs_root = tmp_path / "jobs"
    unsafe, checkpoint = _epoch_store(jobs_root, "unsafe", 1)
    _epoch_store(jobs_root, "newest", 2)
    external = tmp_path / "external.pt"
    external.write_bytes(b"must remain")
    manifest = json.loads(unsafe.manifest_path.read_text(encoding="utf-8"))
    manifest["checkpoint_file"] = "../external.pt"
    unsafe.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    old_timestamp = 946684800
    os.utime(unsafe.manifest_path, (old_timestamp, old_timestamp))

    report = CheckpointIndex(jobs_root).prune_epochs(
        max_candidates_per_identity=1,
        max_age_days=30,
    )

    assert report.rows_removed == 1
    assert report.manifests_removed == 0
    assert report.checkpoint_files_removed == 0
    assert external.read_bytes() == b"must remain"
    assert io_path(checkpoint).exists()
    assert unsafe.manifest_path.exists()


def test_epoch_retention_keeps_recent_overflow(tmp_path):
    jobs_root = tmp_path / "jobs"
    recent, _ = _epoch_store(jobs_root, "recent-low", 1)
    _epoch_store(jobs_root, "newest", 2)
    os.utime(recent.manifest_path, None)

    report = CheckpointIndex(jobs_root).prune_epochs(
        max_candidates_per_identity=1,
        max_age_days=30,
    )

    assert report.rows_removed == 0
    assert CheckpointIndex(jobs_root).epoch_count() == 2
    assert recent.manifest_path.exists()


def test_job_manager_retention_is_disabled_by_default_and_opt_in(tmp_path):
    jobs_root = tmp_path / "jobs"
    _epoch_store(jobs_root, "older", 1)
    _epoch_store(jobs_root, "newer", 2)

    default_manager = JobManager(jobs_root, runner=lambda _context: {})
    try:
        assert default_manager.checkpoint_retention_report is None
        assert CheckpointIndex(jobs_root).epoch_count() == 2
    finally:
        default_manager.shutdown()

    pruning_manager = JobManager(
        jobs_root,
        runner=lambda _context: {},
        checkpoint_retention_days=30,
        checkpoint_retention_per_identity=1,
    )
    try:
        assert pruning_manager.checkpoint_retention_report is not None
        assert pruning_manager.checkpoint_retention_report.rows_removed == 1
        assert CheckpointIndex(jobs_root).epoch_count() == 1
    finally:
        pruning_manager.shutdown()


def test_epoch_retention_validates_policy(tmp_path):
    index = CheckpointIndex(tmp_path / "jobs")

    for candidates, days in ((0, 30), (1, 0), (True, 30), (1, True)):
        try:
            index.prune_epochs(
                max_candidates_per_identity=candidates,
                max_age_days=days,
            )
        except ValueError:
            pass
        else:
            raise AssertionError("invalid retention policy was accepted")


@pytest.mark.parametrize("kind", ["stage", "epoch"])
def test_missing_manifest_discards_only_index_row_and_preserves_artifacts(tmp_path, kind):
    jobs_root = tmp_path / "jobs"
    index = CheckpointIndex(jobs_root)
    if kind == "stage":
        manifest = jobs_root / "source" / "stages" / "pod.json"
        manifest.parent.mkdir(parents=True)
        checkpoint = jobs_root / "source" / "checkpoints" / "pod.pt"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"retained original stage")
        content = _manifest(checkpoint)
        manifest.write_text(json.dumps(content), encoding="utf-8")
        assert index.register(manifest, content)
        query, count = index.candidates, index.count
        identity = dict(component="PODReducer", node_id="pod", execution_fingerprint="a" * 64)
    else:
        store, checkpoint = _epoch_store(jobs_root, "source", 1)
        manifest = store.manifest_path
        query, count = index.epoch_candidates, index.epoch_count
        identity = dict(component="LSTMBlackbox", node_id="network", execution_fingerprint="f" * 64)
    assert len(query(**identity)) == count() == 1
    # Simulate a missing pointer by moving only this test's generated manifest.
    backup = manifest.with_suffix(".saved")
    manifest.rename(backup)
    before = {p: p.read_bytes() for p in (jobs_root / "source").rglob("*") if p.is_file()}
    assert query(**identity) == []
    assert count() == 0
    assert io_path(checkpoint).is_file() and io_path(backup).is_file()
    assert before == {p: p.read_bytes() for p in (jobs_root / "source").rglob("*") if p.is_file()}
    assert query(**identity) == []
