"""Production execution must not reuse the pre-resume anomaly stage contract."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.node_runner import (
    NodeExecutionContext,
    NodeExecutionEnvelope,
    NodeExecutionError,
    NodeExecutionResult,
)
from dsnnml.service.runner import (
    DefaultJobRunner,
    JobContext,
    build_production_node_runner_registry,
)
from dsnnml.service.stage_manifest import StageManifestStore, stage_fingerprint
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_anomaly_api import _dataset, _request
from tests.service.test_field_surrogate_cancellation import _CancelAt
from tests.service.test_field_surrogate_cancellation import _dataset as _field_dataset

ROOT = Path(__file__).resolve().parents[2]


def _job_context(workspace, request):
    workspace.mkdir(exist_ok=True)
    return JobContext(
        job_id=workspace.name,
        device="cpu",
        job_dir=workspace,
        events_path=workspace / "events.jsonl",
        card_path=workspace / "card.json",
        model_path=workspace / "onnx" / "blackbox_step.onnx",
        extra={
            "model_graph": request["recipe_snapshot"],
            "production_order": request,
        },
    )


@pytest.mark.parametrize("old_parameters", [{}, {"__anomaly_execution_contract__": "2.0"}])
def test_same_run_with_legacy_anomaly_stage_reexecutes_current_training_contract(tmp_path, old_parameters):
    data_path = tmp_path / "windows.npz"
    _dataset(data_path)
    request = _request(data_path)
    workspace = tmp_path / "run"
    runner = DefaultJobRunner(
        node_runners=build_production_node_runner_registry(
            "TransformerAnomalyDetector",
        )
    )
    first = _job_context(workspace, request)
    runner(first)

    store = StageManifestStore(workspace / "stages")
    manifest = store.list()[0]
    envelope = NodeExecutionEnvelope.from_dict(manifest["execution_envelope"])
    # Both unversioned stages and pre-native-snapshot contract 2.0 are obsolete.
    # Keep real model/report files and publish a valid old cache through the
    # public manifest API, including matching file digests.
    legacy_fingerprint = stage_fingerprint(
        first.extra["execution_profile"],
        "TransformerAnomalyDetector",
        inputs=envelope.inputs,
        execution_parameters=old_parameters,
        config_digest=first.extra["config_digest"],
    )
    envelope = replace(envelope, execution_fingerprint=legacy_fingerprint)
    legacy_context = NodeExecutionContext(
        component=envelope.component,
        node_id=envelope.node_id,
        stage_id=envelope.stage_id,
        inputs=envelope.inputs,
        execution_fingerprint=legacy_fingerprint,
        envelope=envelope,
    )
    card_path = Path(manifest["artifacts"]["base_card"])
    legacy_card = json.loads(card_path.read_text(encoding="utf-8"))
    legacy_card["training"]["resume_supported"] = False
    for key in (
        "resume_granularity",
        "resume_device_policy",
        "resumed_from_epoch",
        "resume_status",
        "resume_source_job_id",
    ):
        legacy_card["training"].pop(key, None)
    card_path.write_text(json.dumps(legacy_card), encoding="utf-8")
    legacy_result = NodeExecutionResult.from_transport_dict(manifest)
    store.started(legacy_context)
    store.succeeded(legacy_context, legacy_result)
    assert store.restore(legacy_context) is not None

    resumed = _job_context(workspace, request)
    summary = runner(resumed)

    current_card = json.loads(resumed.card_path.read_text(encoding="utf-8"))
    assert current_card["training"]["resume_supported"] is True
    assert current_card["training"]["resume_granularity"] == "completed_epoch"
    assert summary["resumed_from_epoch"] == 0
    current_stage = StageManifestStore(workspace / "stages").list()[0]
    assert current_stage["execution_fingerprint"] != legacy_fingerprint
    assert current_stage["cache_validation"]["status"] == "miss"
    assert current_stage["cache_validation"]["reason"] == "manifest_mismatch:execution_fingerprint"


def test_field_surrogate_rejects_explicit_epoch_from_unversioned_loss_contract(tmp_path):
    data_path = _field_dataset(tmp_path / "fields.npz")
    request = json.loads(
        (ROOT / "sample_data/minimal_field_surrogate/production_order.local.json").read_text(
            encoding="utf-8"
        )
    )
    request["data_bindings"]["surrogate.training_data"] = {
        "artifact_id": "cache-contract-fields",
        "uri": str(data_path),
        "format": "npz",
    }
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("FieldSurrogate"))
    source = _job_context(tmp_path / "source", request)
    source.cancellation_token = _CancelAt("field_surrogate_epoch_complete")
    with pytest.raises(CancellationRequested):
        runner(source)
    manifest = StageManifestStore(source.job_dir / "stages").list()[0]
    envelope = NodeExecutionEnvelope.from_dict(manifest["execution_envelope"])
    current_store = RunCheckpointStore(
        source.job_dir / "checkpoints/in_progress",
        component="FieldSurrogate",
        node_id=envelope.node_id,
        execution_fingerprint=envelope.execution_fingerprint,
    )
    payload, status = current_store.load(current_store.root)
    assert status == "restored"
    assert payload["completed_epoch"] == 1
    legacy_fingerprint = stage_fingerprint(
        source.extra["execution_profile"],
        "FieldSurrogate",
        inputs=envelope.inputs,
        execution_parameters={},
        config_digest=source.extra["config_digest"],
    )
    # Persist an otherwise valid completed epoch using the 0.1.2 identity. The
    # current version must not combine its batched reduction with old history.
    legacy_store = RunCheckpointStore(
        current_store.root,
        component="FieldSurrogate",
        node_id=envelope.node_id,
        execution_fingerprint=legacy_fingerprint,
    )
    legacy_store.save(payload, completed_epoch=1)
    target = _job_context(tmp_path / "target", request)
    target.extra["run_resume_sources"] = [(source.job_id, source.job_dir)]
    preserved = {path: path.read_bytes() for path in source.job_dir.rglob("*") if path.is_file()}

    # An explicit source is strict under the current FieldSurrogate contract.
    # Old identities must not silently turn a retry into fresh training.
    with pytest.raises(NodeExecutionError, match="FieldSurrogate resume rejected: execution_fingerprint_mismatch"):
        runner(target)

    assert not target.card_path.exists() and not target.model_path.exists()
    events = target.events_path.read_text(encoding="utf-8").splitlines() if target.events_path.exists() else []
    assert not any(json.loads(line).get("event") == "epoch" for line in events)
    assert {path: path.read_bytes() for path in source.job_dir.rglob("*") if path.is_file()} == preserved
    new_manifest = StageManifestStore(target.job_dir / "stages").list()[0]
    assert new_manifest["execution_fingerprint"] != legacy_fingerprint
    assert new_manifest["status"] == "failed"
