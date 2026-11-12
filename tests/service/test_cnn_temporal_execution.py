"""Two real CPU workers, typed flow, manifests and fail-closed retries."""

import copy
import json

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_temporal_delivery import MANIFEST
from dsnnml.service.cnn_temporal_execution import run_cnn_temporal_graph
from dsnnml.service.node_execution_backend import (
    InlineNodeExecutionBackend,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_executor_policy import NodeExecutorKind
from dsnnml.service.node_runner import NodeExecutionError, NodeRunnerRegistry
from dsnnml.service.runner import (
    build_production_node_runner,
    build_production_node_runner_registry,
)
from tests.service.test_cnn_temporal_graph import recipe
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import source as source
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_cnn_temporal_stage import case as case
from tests.service.test_cnn_temporal_training import OPTIONS, Interrupt


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: pytest.fail("CPU-only execution"))


def graph(case):
    raw = recipe(case["parent"].name, case["expected_source_identity"], case["parameters"])
    raw["nodes"][1]["parameters"] = copy.deepcopy(OPTIONS)
    raw["metadata"]["cnn_temporal_execution"] = {"extraction_batch_size": 2, "evaluation_batch_size": 2}
    return raw


def inline():
    registry = NodeRunnerRegistry()
    for component in ("CNNFieldEncoder", "LSTMBlackbox"):
        registry.register(build_production_node_runner(component))
    return InlineNodeExecutionBackend(registry)


def run(case, **kwargs):
    return run_cnn_temporal_graph(case["workspace"], graph(case), case["artifact"], **kwargs)


def test_two_spawned_workers_publish_typed_stages_and_reuse_with_source_revalidation(case):
    before = files(case["parent"])
    outcome = run(case)
    assert outcome.execution_order == ("cnn", "lstm")
    assert outcome.results["cnn"].stage_id == "stage-1"
    assert outcome.results["lstm"].stage_id == "stage-2"
    final = outcome.output_result
    assert final.outputs["summary"]["sample_count"] == 3
    assert not final.outputs["summary"]["delivery_reused"]
    assert set(final.output_artifacts) == {"predictions"}
    assert final.artifacts["model"] == str(case["workspace"] / "onnx/blackbox_step.onnx")
    card = json.loads((case["workspace"] / "cnn_temporal/base_card.json").read_text(encoding="utf-8"))
    assert card["job_id"] == case["workspace"].name
    assert card["num_params"] > 0 and not card["extra"]["production_ready"]
    assert (case["workspace"] / "cnn_temporal_publication.json").is_file()
    manifests = [json.loads(p.read_text(encoding="utf-8")) for p in (case["workspace"] / "stages").glob("*.json")]
    assert len(manifests) == 2 and all(m["status"] == "succeeded" for m in manifests)
    assert all(m["execution_runtime"]["executor"] == "node_process" for m in manifests)
    checkpoints = files(case["workspace"] / "cnn_temporal_training")
    commit = (case["workspace"] / MANIFEST).read_bytes()
    again = run(case)
    assert again.results["cnn"].outputs["summary"]["feature_stage_reused"]
    assert again.output_result.outputs["summary"]["delivery_reused"]
    assert not any(result.cache_hit for result in again.results.values())
    assert files(case["workspace"] / "cnn_temporal_training") == checkpoints
    assert (case["workspace"] / MANIFEST).read_bytes() == commit
    assert files(case["parent"]) == before
    # Generic succeeded manifests must not bypass original data verification.
    from dsnnml.domain.artifacts import ArtifactRef
    ArtifactRef.from_value(case["artifact"]).local_path().write_bytes(b"broken dataset")
    with pytest.raises(NodeExecutionError):
        run(case)
    assert (case["workspace"] / MANIFEST).read_bytes() == commit


def test_explicit_cross_run_epoch_resume_and_source_unchanged(case):
    with pytest.raises(CancellationRequested):
        run(case, backend=inline(), cancellation_token=Interrupt())
    old = case["workspace"]
    before = files(old)
    target = old.parent / "node-retry"
    target.mkdir()
    case["workspace"] = target
    resumed = run(case, resume_source_run_id=old.name)
    assert resumed.output_result.outputs["summary"]["sample_count"] == 3
    assert files(old) == before
    assert (target / MANIFEST).is_file()


def test_export_failure_retains_epoch_and_worker_retry_never_updates(case, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(torch.onnx, "export", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("export failed")))
        with pytest.raises(NodeExecutionError):
            run(case, backend=inline())
    checkpoints = files(case["workspace"] / "cnn_temporal_training")
    assert checkpoints and not (case["workspace"] / MANIFEST).exists()
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("retry retrained"))
    result = run(case, backend=inline())
    assert result.output_result.outputs["summary"]["sample_count"] == 3
    assert files(case["workspace"] / "cnn_temporal_training") == checkpoints


def test_registration_failure_keeps_delivery_and_retries_without_training(case, monkeypatch):
    import dsnnml.service.cnn_temporal_publication as publication
    original = publication.os.link
    with monkeypatch.context() as patch:
        def broken(src, dst):
            if dst.name == publication.RECEIPT:
                raise OSError("registration disk error")
            return original(src, dst)
        patch.setattr(publication.os, "link", broken)
        with pytest.raises(NodeExecutionError):
            run(case, backend=inline())
    assert (case["workspace"] / MANIFEST).exists()
    assert not (case["workspace"] / publication.RECEIPT).exists()
    checkpoint = files(case["workspace"] / "cnn_temporal_training")
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("registration retry trained"))
    result = run(case, backend=inline())
    assert result.output_result.outputs["summary"]["delivery_reused"]
    assert (case["workspace"] / publication.RECEIPT).exists()
    assert files(case["workspace"] / "cnn_temporal_training") == checkpoint


def test_cross_run_export_retry_uses_local_checkpoint_and_pins_lineage(case, monkeypatch):
    with pytest.raises(CancellationRequested):
        run(case, backend=inline(), cancellation_token=Interrupt())
    old = case["workspace"]
    before = files(old)
    target = old.parent / "cross-export-retry"
    target.mkdir()
    case["workspace"] = target
    with monkeypatch.context() as patch:
        patch.setattr(torch.onnx, "export", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("export failed")))
        with pytest.raises(NodeExecutionError):
            run(case, backend=inline(), resume_source_run_id=old.name)
    checkpoints = files(target / "cnn_temporal_training")
    assert checkpoints
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("cross-Run retry retrained"))
    result = run(case, backend=inline(), resume_source_run_id=old.name)
    assert result.output_result.outputs["summary"]["sample_count"] == 3
    assert files(target / "cnn_temporal_training") == checkpoints
    assert files(old) == before
    with pytest.raises(ValueError, match="cannot be changed"):
        run(case, backend=inline())


@pytest.mark.parametrize("fault", ["feature_uri", "feature_checksum", "feature_identity", "envelope", "recipe", "stage", "gpu", "fmu"])
def test_node_rejects_bad_transport_before_lstm_update(case, monkeypatch, fault):
    from dataclasses import replace
    base = inline()
    class CorruptBackend:
        kind = NodeExecutorKind.INLINE
        def execute(self, request, **kwargs):
            if request.envelope.component == "LSTMBlackbox":
                envelope, runtime = request.envelope, request.runtime
                artifact = envelope.inputs["features"]
                if fault.startswith("feature"):
                    if fault == "feature_uri":
                        artifact = replace(artifact, uri=(case["workspace"] / "other.npz").as_uri())
                    elif fault == "feature_checksum":
                        artifact = replace(artifact, checksum="sha256:" + "0" * 64)
                    else:
                        artifact = replace(artifact, metadata={"stage_identity": "0" * 64})
                    envelope = replace(envelope, inputs={"features": artifact})
                elif fault == "envelope":
                    envelope = replace(envelope, parameters={**envelope.parameters, "lr": .01})
                elif fault == "recipe":
                    metadata = copy.deepcopy(runtime.metadata)
                    metadata["recipe_snapshot"]["nodes"][1]["parameters"]["lr"] = .01
                    runtime = replace(runtime, metadata=metadata)
                    envelope = replace(envelope, parameters={**envelope.parameters, "lr": .01})
                elif fault == "stage":
                    envelope = replace(envelope, stage_id="stage-9")
                elif fault == "gpu":
                    runtime = replace(runtime, device="cuda:0")
                else:
                    runtime = replace(runtime, metadata={**runtime.metadata, "requested_delivery_format": "fmu"})
                request = replace(request, envelope=envelope, runtime=runtime)
            return base.execute(request, **kwargs)
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("invalid transport trained"))
    with pytest.raises(NodeExecutionError):
        run(case, backend=CorruptBackend())
    assert not (case["workspace"] / MANIFEST).exists()


def test_run_recipe_cannot_be_replaced_or_retry_from_another_recipe(case):
    with pytest.raises(CancellationRequested):
        run(case, backend=inline(), cancellation_token=Interrupt())
    before = files(case["workspace"])
    changed = graph(case)
    changed["nodes"][1]["parameters"]["lr"] = .01
    with pytest.raises(ValueError, match="cannot be changed"):
        run_cnn_temporal_graph(case["workspace"], changed, case["artifact"], backend=inline())
    assert files(case["workspace"]) == before
    new = case["workspace"].parent / "other-retry"
    new.mkdir()
    with pytest.raises(ValueError, match="different immutable"):
        run_cnn_temporal_graph(new, changed, case["artifact"], resume_source_run_id=case["workspace"].name)
    assert not list(new.iterdir())


def test_committed_delivery_missing_checkpoint_never_starts_training(case, monkeypatch):
    run(case, backend=inline())
    root = case["workspace"] / "cnn_temporal_training"
    for path in root.iterdir():
        path.unlink()  # This test's temporary recovery files only.
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("committed delivery retrained"))
    with pytest.raises(NodeExecutionError, match="fully completed"):
        run(case, backend=inline())


def test_spawn_backend_is_used_by_default(case, monkeypatch):
    seen = []
    original = NodeProcessExecutionBackend.execute
    def observe(self, request, **kwargs):
        seen.append(request.envelope.component)
        return original(self, request, **kwargs)
    monkeypatch.setattr(NodeProcessExecutionBackend, "execute", observe)
    run(case)
    assert seen == ["CNNFieldEncoder", "LSTMBlackbox"]
    assert build_production_node_runner_registry("CNNFieldEncoder")
