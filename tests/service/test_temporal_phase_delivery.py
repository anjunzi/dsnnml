"""A proven failed upstream must remain traceable through actual delivery."""

import json

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_pretraining_execution import execute, node_context, started_retry


def change_phase_after_onnx_publish(context):
    import os
    from pathlib import Path
    from unittest.mock import patch

    from dsnnml.service.temporal_field_execution import execute_temporal_node

    source = next((context.runtime.sibling_workspace("source") / "stages").glob("*.json"))
    original, changed = os.replace, []

    def replace_file(left, right):
        original(left, right)
        if Path(right).name == "blackbox_step.onnx" and not changed:
            source.write_bytes(source.read_bytes() + b" ")
            changed.append(True)

    with patch("os.replace", side_effect=replace_file):
        return execute_temporal_node(context)


def change_phase_after_card(context, number):
    import os
    from pathlib import Path
    from unittest.mock import patch

    from dsnnml.service.temporal_field_execution import execute_temporal_node

    source = next((context.runtime.sibling_workspace("source") / "stages").glob("*.json"))
    original, published = os.replace, []

    def replace_file(left, right):
        original(left, right)
        if Path(right).name == "card.json":
            published.append(str(right))
            if len(published) == number:
                source.write_bytes(source.read_bytes() + b" ")

    with patch("os.replace", side_effect=replace_file):
        return execute_temporal_node(context)


def change_phase_after_base_card(context):
    return change_phase_after_card(context, 1)


def change_phase_after_root_card(context):
    return change_phase_after_card(context, 2)


def hold_completed_network_until_release(context):
    import time

    from dsnnml.service.temporal_field_execution import execute_temporal_node

    result = execute_temporal_node(context)
    ready = context.runtime.workspace_path("active-network-result.json")
    temporary = ready.with_suffix(".tmp")
    temporary.write_text(json.dumps(result.output_artifacts["predicted_coefficients"].to_dict()), encoding="utf-8")
    temporary.replace(ready)
    deadline = time.monotonic() + 15
    while not context.runtime.workspace_path("release-active-network").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("synthetic active-network release did not arrive")
        time.sleep(.02)
    return result


def change_trained_source_after_onnx_publish(context):
    import os
    from pathlib import Path
    from unittest.mock import patch

    from dsnnml.service.temporal_field_execution import execute_temporal_node

    source_id = context.runtime.metadata["resume_source_run_id"]
    source = next((context.runtime.sibling_workspace(source_id) / "checkpoints/in_progress").glob("*-resume.json"))
    original, changed = os.replace, []

    def replace_file(left, right):
        original(left, right)
        if Path(right).name == "blackbox_step.onnx" and not changed:
            source.write_bytes(source.read_bytes() + b" ")
            changed.append(True)

    with patch("os.replace", side_effect=replace_file):
        return execute_temporal_node(context)


def decoder_with_occupied_cpu_slot(context):
    from dsnnml.service.pod_projection_worker import _SLOT
    from dsnnml.service.temporal_field_execution import execute_temporal_node

    try:
        with _SLOT:
            try:
                return execute_temporal_node(context)
            except Exception as exc:
                context.runtime.workspace_path("slot-denial.json").write_text(
                    json.dumps({"code": getattr(exc.__cause__, "code", None)}), encoding="utf-8")
                raise
    finally:
        # The refused decoder must not consume or release another caller's slot.
        assert _SLOT.acquire(blocking=False)
        _SLOT.release()


def decoder_context(order, network, upstream):
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.initialization import execution_config_digest
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionEnvelope
    from dsnnml.service.stage_manifest import stage_fingerprint

    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    inputs = {"coefficients": upstream}
    parameters = dict(order.get("delivery_options") or {})
    parameters.update(__temporal_artifact_contract__="2.0", __temporal_ordinary_epoch_contract__="1.0",
                      __temporal_ordinary_order__=order["order_id"])
    fingerprint = stage_fingerprint(profile, "PODDecoder", inputs=inputs,
        execution_parameters=parameters, config_digest=execution_config_digest(profile, order))
    envelope = NodeExecutionEnvelope.from_profile(profile, "PODDecoder", inputs=inputs,
                                                   execution_fingerprint=fingerprint)
    return NodeExecutionContext(component="PODDecoder", node_id=envelope.node_id, stage_id=envelope.stage_id,
        inputs=inputs, execution_fingerprint=fingerprint, envelope=envelope, runtime=network.runtime)


def test_first_training_after_failed_root_delivers_without_erasing_source(tmp_path):
    order, jobs, repository, registered, token = started_retry(tmp_path)
    before = snapshot(jobs / "source")
    store = StageManifestStore(jobs / "pending-child/stages")
    delivery = None
    try:
        pod = execute(node_context(order, jobs, registered, token), store)
        network = node_context(order, jobs, registered, token, component="LSTMBlackbox",
                               upstream=pod.output_artifacts["coefficients"])
        learned = execute(network, store)
        progress = snapshot(jobs / "pending-child/checkpoints")
        output = learned.output_artifacts["predicted_coefficients"]
        weights = output.local_path().read_bytes()
        delivery = execute(decoder_context(order, network, output), store)
        assert delivery.output_artifacts["reconstructed_field"].format == "onnx"
        card = json.loads((jobs / "pending-child/card.json").read_text("utf-8"))
        assert card["training"]["pretraining_source_job_id"] == "source"
        assert card["training"]["resumed_from_epoch"] == 0
        assert snapshot(jobs / "pending-child/checkpoints") == progress
        assert output.local_path().read_bytes() == weights
        assert snapshot(jobs / "source") == before
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run("pending-child"),
                               "status": "succeeded" if delivery is not None else "failed"})


def test_delivery_rejects_resigned_stage_with_wrong_training_source(tmp_path):
    from dataclasses import replace

    import pytest

    from dsnnml.service.node_runner import NodeExecutionError

    order, jobs, repository, registered, token = started_retry(tmp_path)
    store = StageManifestStore(jobs / "pending-child/stages")
    try:
        pod = execute(node_context(order, jobs, registered, token), store)
        network = node_context(order, jobs, registered, token, component="LSTMBlackbox",
                               upstream=pod.output_artifacts["coefficients"])
        learned = execute(network, store)
        upstream = learned.output_artifacts["predicted_coefficients"]
        progress = dict(upstream.metadata["ordinary_progress"], pretraining_source_job_id="unrelated")
        upstream = replace(upstream, metadata={**upstream.metadata, "ordinary_progress": progress})
        stage = store._path(network)
        manifest = json.loads(stage.read_text("utf-8"))
        manifest["output_artifacts"]["predicted_coefficients"]["metadata"]["ordinary_progress"] = progress
        stage.write_text(json.dumps(manifest), encoding="utf-8")
        preserved = {"source": snapshot(jobs / "source"),
                     "checkpoints": snapshot(jobs / "pending-child/checkpoints")}
        weights = upstream.local_path().read_bytes()
        with pytest.raises(NodeExecutionError, match="progress|training source"):
            execute(decoder_context(order, network, upstream), store)
        assert not (jobs / "pending-child/onnx/blackbox_step.onnx").exists()
        assert not (jobs / "pending-child/card.json").exists()
        assert snapshot(jobs / "source") == preserved["source"]
        assert snapshot(jobs / "pending-child/checkpoints") == preserved["checkpoints"]
        assert upstream.local_path().read_bytes() == weights
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run("pending-child"), "status": "failed"})


@pytest.mark.parametrize("fault", ["stable", "ancestor_after_export", "slot_busy"])
def test_trained_child_of_failed_root_delivers_third_run_without_retraining(tmp_path, fault):
    import hashlib
    from dataclasses import replace

    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.s3_temporal_recovery import TRAINING_FIELD, context_for
    from tests.service.test_temporal_phase_lineage import mixed_proposal
    from tests.service.test_temporal_pretraining_execution import completed_phase_retry

    jobs, _, _, _ = completed_phase_retry(tmp_path)
    repository = ProductionOrderRepository(jobs)
    order = repository.get_run_with_order("source")["order"]
    preserved = {name: snapshot(jobs / name) for name in ("source", "pending-child")}
    guard = authority.prepare_recovery(repository, "pending-child", order)
    proposal = mixed_proposal(order, guard["ordinary_recovery"], "third-delivery")
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=tuple(guard["records"][1:]), ordinary_recovery=guard["ordinary_recovery"])
    authority.require_dispatch(repository, "third-delivery")
    repository.upsert_run({**registered, "status": "running"})
    token = authority.begin(repository, "third-delivery", order, "thread")
    (jobs / "third-delivery").mkdir()
    store = StageManifestStore(jobs / "third-delivery/stages",
        restore_sources=[("pending-child", jobs / "pending-child/stages")])
    delivery = None
    try:
        pod_context = context_for(order, jobs, "third-delivery", source_claim=registered[TRAINING_FIELD])
        pod_context = replace(pod_context, runtime=replace(pod_context.runtime,
            metadata={**pod_context.runtime.metadata, "resume_source_run_id": "pending-child",
                "ordinary_launch_token": token, "executor": "node_process"}))
        pod = store.restore(pod_context)
        assert pod is not None
        assert repository.get_run("third-delivery")[authority.FIELD]["temporal_import"]["state"] == "completed"
        network = context_for(order, jobs, "third-delivery", component="LSTMBlackbox",
            upstream=pod.output_artifacts["coefficients"], source_claim=registered[TRAINING_FIELD])
        network = replace(network, runtime=replace(network.runtime, metadata={**network.runtime.metadata,
            "resume_source_run_id": "pending-child", "ordinary_launch_token": token, "executor": "node_process"}))
        learned = execute(network, store)
        output = learned.output_artifacts["predicted_coefficients"]
        progress = snapshot(jobs / "third-delivery/checkpoints")
        weights = output.local_path().read_bytes()
        context = decoder_context(order, network, output)
        if fault == "ancestor_after_export":
            from dsnnml.service.node_runner import (
                FunctionNodeRunner,
                NodeExecutionError,
                NodeExecutionRequest,
                NodeRunnerRegistry,
            )
            from dsnnml.service.node_worker import NodeProcessExecutor

            source = next((jobs / "pending-child/checkpoints/in_progress").glob("*-resume.json"))
            saved = source.read_bytes()
            request = NodeExecutionRequest(request_id=f"third-delivery:{context.stage_id}:{context.node_id}",
                                           envelope=context.envelope, runtime=context.runtime)
            registry = NodeRunnerRegistry()
            registry.register(FunctionNodeRunner("PODDecoder", change_trained_source_after_onnx_publish))
            with pytest.raises(NodeExecutionError, match="RecoveryStopUnverifiedError"):
                NodeProcessExecutor(timeout_seconds=30).execute(registry, request, observer=store)
            assert source.read_bytes() == saved + b" "
            assert (jobs / "third-delivery/onnx/blackbox_step.onnx").is_file()
            assert not (jobs / "third-delivery/card.json").exists()
            assert json.loads(store._path(context).read_text("utf-8"))["status"] == "failed"
            preserved["pending-child"][str(source)] = hashlib.sha256(saved + b" ").hexdigest()
        elif fault == "slot_busy":
            from dsnnml.service.node_runner import (
                FunctionNodeRunner,
                NodeExecutionError,
                NodeExecutionRequest,
                NodeRunnerRegistry,
            )
            from dsnnml.service.node_worker import NodeProcessExecutor

            request = NodeExecutionRequest(request_id=f"third-delivery:{context.stage_id}:{context.node_id}",
                                           envelope=context.envelope, runtime=context.runtime)
            registry = NodeRunnerRegistry()
            registry.register(FunctionNodeRunner("PODDecoder", decoder_with_occupied_cpu_slot))
            with pytest.raises(NodeExecutionError, match="RecoveryStopUnverifiedError"):
                NodeProcessExecutor(timeout_seconds=30).execute(registry, request, observer=store)
            assert json.loads((jobs / "third-delivery/slot-denial.json").read_text("utf-8")) == {
                "code": "TEMPORAL_LINEAGE_INSPECTION_BUSY"}
            assert not (jobs / "third-delivery/onnx/blackbox_step.onnx").exists()
            assert not (jobs / "third-delivery/card.json").exists()
            assert json.loads(store._path(context).read_text("utf-8"))["status"] == "failed"
        else:
            delivery = execute(context, store)
            assert delivery.output_artifacts["reconstructed_field"].format == "onnx"
            card = json.loads((jobs / "third-delivery/card.json").read_text("utf-8"))
            assert card["training"]["resumed_from_epoch"] == 2
            assert card["training"]["resume_source_job_id"] == "pending-child"
            assert "pretraining_source_job_id" not in card["training"]
        assert snapshot(jobs / "third-delivery/checkpoints") == progress
        assert output.local_path().read_bytes() == weights
        assert all(snapshot(jobs / name) == files for name, files in preserved.items())
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run("third-delivery"),
                               "status": "succeeded" if delivery is not None else "failed"})


def test_phase_change_after_onnx_publish_keeps_partial_and_rejects_success(tmp_path):
    import pytest

    from dsnnml.service.node_runner import (
        FunctionNodeRunner,
        NodeExecutionError,
        NodeExecutionRequest,
        NodeRunnerRegistry,
    )
    from dsnnml.service.node_worker import NodeProcessExecutor

    order, jobs, repository, registered, token = started_retry(tmp_path)
    store = StageManifestStore(jobs / "pending-child/stages")
    try:
        pod = execute(node_context(order, jobs, registered, token), store)
        network = node_context(order, jobs, registered, token, component="LSTMBlackbox",
                               upstream=pod.output_artifacts["coefficients"])
        learned = execute(network, store)
        upstream = learned.output_artifacts["predicted_coefficients"]
        context = decoder_context(order, network, upstream)
        request = NodeExecutionRequest(request_id=f"pending-child:{context.stage_id}:{context.node_id}",
                                       envelope=context.envelope, runtime=context.runtime)
        registry = NodeRunnerRegistry()
        registry.register(FunctionNodeRunner("PODDecoder", change_phase_after_onnx_publish))
        source = next((jobs / "source/stages").glob("*.json"))
        saved = source.read_bytes()
        progress = snapshot(jobs / "pending-child/checkpoints")
        weights = upstream.local_path().read_bytes()
        with pytest.raises(NodeExecutionError, match="RecoveryStopUnverifiedError"):
            NodeProcessExecutor(timeout_seconds=30).execute(registry, request, observer=store)
        assert source.read_bytes() == saved + b" "
        assert (jobs / "pending-child/onnx/blackbox_step.onnx").is_file()
        assert not (jobs / "pending-child/card.json").exists()
        assert json.loads(store._path(context).read_text("utf-8"))["status"] == "failed"
        assert snapshot(jobs / "pending-child/checkpoints") == progress
        assert upstream.local_path().read_bytes() == weights
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run("pending-child"), "status": "failed"})


def test_delivery_rejects_resigned_model_not_matching_committed_best_state(tmp_path):
    import hashlib
    from dataclasses import replace

    import pytest
    import torch

    from dsnnml.service.node_runner import NodeExecutionError

    order, jobs, repository, registered, token = started_retry(tmp_path)
    store = StageManifestStore(jobs / "pending-child/stages")
    try:
        pod = execute(node_context(order, jobs, registered, token), store)
        network = node_context(order, jobs, registered, token, component="LSTMBlackbox",
                               upstream=pod.output_artifacts["coefficients"])
        learned = execute(network, store)
        upstream = learned.output_artifacts["predicted_coefficients"]
        path = upstream.local_path()
        payload = torch.load(path, map_location="cpu", weights_only=True)
        key = next(name for name in payload["state_dict"] if "weight_ih" in name)
        payload["state_dict"][key].reshape(-1)[0] += .25
        torch.save(payload, path)
        changed = path.read_bytes()
        digest = hashlib.sha256(changed).hexdigest()
        upstream = replace(upstream, checksum="sha256:" + digest)
        stage = store._path(network)
        manifest = json.loads(stage.read_text("utf-8"))
        manifest["output_artifacts"]["predicted_coefficients"] = upstream.to_dict()
        manifest["artifact_integrity"]["checkpoint"].update(sha256=digest, size_bytes=len(changed))
        manifest["outputs"]["stage_state"]["checksum"] = upstream.checksum
        stage.write_text(json.dumps(manifest), encoding="utf-8")
        before = {"source": snapshot(jobs / "source"),
                  "checkpoints": snapshot(jobs / "pending-child/checkpoints")}
        with pytest.raises(NodeExecutionError, match="committed best checkpoint"):
            execute(decoder_context(order, network, upstream), store)
        assert not (jobs / "pending-child/onnx/blackbox_step.onnx").exists()
        assert not (jobs / "pending-child/card.json").exists()
        assert path.read_bytes() == changed
        assert snapshot(jobs / "source") == before["source"]
        assert snapshot(jobs / "pending-child/checkpoints") == before["checkpoints"]
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run("pending-child"), "status": "failed"})


@pytest.mark.parametrize("number,handler", [(1, change_phase_after_base_card), (2, change_phase_after_root_card)])
def test_phase_change_after_card_keeps_partial_and_rejects_success(tmp_path, number, handler):
    from dsnnml.service.node_runner import (
        FunctionNodeRunner,
        NodeExecutionError,
        NodeExecutionRequest,
        NodeRunnerRegistry,
    )
    from dsnnml.service.node_worker import NodeProcessExecutor

    order, jobs, repository, registered, token = started_retry(tmp_path)
    store = StageManifestStore(jobs / "pending-child/stages")
    try:
        pod = execute(node_context(order, jobs, registered, token), store)
        network = node_context(order, jobs, registered, token, component="LSTMBlackbox",
                               upstream=pod.output_artifacts["coefficients"])
        upstream = execute(network, store).output_artifacts["predicted_coefficients"]
        context = decoder_context(order, network, upstream)
        request = NodeExecutionRequest(request_id=f"pending-child:{context.stage_id}:{context.node_id}",
                                       envelope=context.envelope, runtime=context.runtime)
        registry = NodeRunnerRegistry()
        registry.register(FunctionNodeRunner("PODDecoder", handler))
        source = next((jobs / "source/stages").glob("*.json"))
        saved = source.read_bytes()
        progress = snapshot(jobs / "pending-child/checkpoints")
        weights = upstream.local_path().read_bytes()
        with pytest.raises(NodeExecutionError, match="RecoveryStopUnverifiedError"):
            NodeProcessExecutor(timeout_seconds=30).execute(registry, request, observer=store)
        assert source.read_bytes() == saved + b" "
        assert (jobs / "pending-child/onnx/blackbox_step.onnx").is_file()
        assert len(list((jobs / "pending-child").rglob("card.json"))) == number
        assert (jobs / "pending-child/card.json").exists() is (number == 2)
        assert json.loads(store._path(context).read_text("utf-8"))["status"] == "failed"
        assert snapshot(jobs / "pending-child/checkpoints") == progress
        assert upstream.local_path().read_bytes() == weights
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run("pending-child"), "status": "failed"})


def test_delivery_rejects_real_active_network_even_when_weights_exist(tmp_path):
    import time
    from concurrent.futures import ThreadPoolExecutor

    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.node_runner import (
        FunctionNodeRunner,
        NodeExecutionError,
        NodeExecutionRequest,
        NodeRunnerRegistry,
    )
    from dsnnml.service.node_worker import NodeProcessExecutor

    order, jobs, repository, registered, token = started_retry(tmp_path)
    root = jobs / "pending-child"
    store = StageManifestStore(root / "stages")
    try:
        pod = execute(node_context(order, jobs, registered, token), store)
        network = node_context(order, jobs, registered, token, component="LSTMBlackbox",
                               upstream=pod.output_artifacts["coefficients"])
        request = NodeExecutionRequest(request_id=f"pending-child:{network.stage_id}:{network.node_id}",
                                       envelope=network.envelope, runtime=network.runtime)
        registry = NodeRunnerRegistry()
        registry.register(FunctionNodeRunner("LSTMBlackbox", hold_completed_network_until_release))
        before = snapshot(jobs / "source")
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(NodeProcessExecutor(timeout_seconds=30).execute, registry, request, observer=store)
            try:
                ready = root / "active-network-result.json"
                deadline = time.monotonic() + 25
                while not ready.exists():
                    if future.done():
                        future.result()
                        pytest.fail("network returned before the active-process check")
                    assert time.monotonic() < deadline, "network did not finish its synthetic training"
                    time.sleep(.02)
                upstream = ArtifactRef.from_value(json.loads(ready.read_text("utf-8")))
                weights = upstream.local_path().read_bytes()
                progress = snapshot(root / "checkpoints")
                assert not future.done()
                with pytest.raises(NodeExecutionError, match="recorded, stopped upstream invocation"):
                    execute(decoder_context(order, network, upstream), store)
                assert not (root / "card.json").exists()
                assert not (root / "onnx/blackbox_step.onnx").exists()
                assert upstream.local_path().read_bytes() == weights
                assert snapshot(root / "checkpoints") == progress
                assert snapshot(jobs / "source") == before
            finally:
                (root / "release-active-network").touch()
                future.result(timeout=15)
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run("pending-child"), "status": "failed"})
