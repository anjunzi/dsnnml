from __future__ import annotations

import hashlib
import json

from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.training.resume_checkpoint import RunCheckpointStore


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


def test_rebuild_indexes_existing_epoch_manifest(tmp_path):
    jobs_root = tmp_path / "jobs"
    store = RunCheckpointStore(
        jobs_root / "failed" / "checkpoints" / "in_progress",
        component="LSTMBlackbox",
        node_id="network",
        execution_fingerprint="e" * 64,
    )
    store.save({"value": 3}, completed_epoch=3)
    index = CheckpointIndex(jobs_root)

    assert index.rebuild() == 1
    candidates = index.epoch_candidates(
        component="LSTMBlackbox",
        node_id="network",
        execution_fingerprint="e" * 64,
    )
    assert len(candidates) == 1
    assert candidates[0].source_job_id == "failed"
    assert candidates[0].completed_epoch == 3
