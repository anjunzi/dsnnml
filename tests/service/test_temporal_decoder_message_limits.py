"""UTF-8 byte limits through enrolled decoders, without synthetic numerical reports."""

import json
from dataclasses import replace

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest
import torch

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.node_execution_backend import NodeProcessExecutionBackend
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.runner import build_production_node_runner_registry
from dsnnml.service.s3_temporal_recovery import PRETRAINING_FIELD, TRAINING_FIELD, context_for
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.temporal_message_worker import encoded_decoder
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_completed_pod_unstarted import completed_source
from tests.service.test_temporal_phase_delivery import decoder_context
from tests.service.test_temporal_ready_registration import proposal_for


def start_child(source, run_id):
    order, jobs, repository, source_id = source
    guard = authority.prepare_recovery(repository, source_id, order)
    preserved = {r["run"]["job_id"]: snapshot(jobs / r["run"]["job_id"]) for r in guard["records"]}
    proposal = proposal_for(order, source_id, run_id)
    proposal.update(root_job_id=guard["records"][-1]["run"]["job_id"],
                    attempt=len(guard["records"]) + 1, **guard.get("temporal_retry_fields", {}))
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=tuple(guard["records"][1:]), ordinary_recovery=guard["ordinary_recovery"])
    authority.require_dispatch(repository, run_id)
    root = jobs / run_id
    root.mkdir()
    repository.upsert_run({**registered, "status": "running"})
    token = authority.begin(repository, run_id, order, "thread")
    store = StageManifestStore(root / "stages", restore_sources=[(source_id, jobs / source_id / "stages")])

    def node(component, upstream=None):
        context = context_for(order, jobs, run_id, component=component, upstream=upstream,
            pretraining_claim=registered.get(PRETRAINING_FIELD), source_claim=registered.get(TRAINING_FIELD))
        return replace(context, runtime=replace(context.runtime, metadata={**context.runtime.metadata,
            "resume_source_run_id": source_id, "ordinary_launch_token": token, "executor": "node_process"}))

    try:
        pod = store.restore(node("PODReducer"))
        assert pod is not None
        assert repository.get_run(run_id)[authority.FIELD]["temporal_import"]["state"] == "completed"
        network = node("LSTMBlackbox", pod.output_artifacts["coefficients"])
        # Preparation uses the unchanged production training policy: each
        # isolated numerical reader keeps its 30s limit, while the trainer is
        # not incorrectly assigned the decoder's whole-node deadline.
        request = NodeExecutionRequest(request_id=f"{run_id}:{network.stage_id}:{network.node_id}",
                                       envelope=network.envelope, runtime=network.runtime)
        learned = NodeProcessExecutionBackend(build_production_node_runner_registry).execute(request, observer=store)
        context = decoder_context(order, network, learned.output_artifacts["predicted_coefficients"])
        return token, store, context, preserved
    except BaseException:
        authority.returned(token)
        repository.upsert_run({**repository.get_run(run_id), "status": "failed"})
        raise


@pytest.fixture(scope="module")
def message_sources(tmp_path_factory, request):
    encoding = request.param
    with pytest.MonkeyPatch.context() as patcher:
        ready = completed_source(tmp_path_factory.mktemp("message-" + encoding), patcher,
                                 network_node_id="时序" if encoding == "zh" else "network")
    order, jobs, repository, _ = ready
    # One real two-epoch source per encoding, stopped before decoder delivery.
    # Subsequent lineage cases inherit its complete budget and cannot train anew.
    trained_id = "message-trained-source"
    token, _, _, preserved = start_child(ready, trained_id)
    authority.returned(token)
    repository.upsert_run({**repository.get_run(trained_id), "status": "failed"})
    assert all(snapshot(jobs / name) == files for name, files in preserved.items())
    state = torch.load(next((jobs / trained_id / "checkpoints/in_progress").glob("*.pt")),
                       map_location="cpu", weights_only=True)["ordinary_state"]
    assert state["completed_epoch"] == 2
    return encoding, ready, (order, jobs, repository, trained_id), state


# Ready reports have only fixed ASCII IDs/version/digests. Their UTF-8 case is
# structurally inapplicable; do not forge a report or relax the binding-name
# contract just to insert Chinese. Real network node names appear in requests
# and trained-lineage reports, without changing numerical parameters.
WIRE_CASES = [(encoding, branch, direction, size)
              for encoding in ("ascii", "zh") for size in (2097152, 2097153)
              for direction in ("request", "report") for branch in ("ready", "lineage")
              if not (encoding == "zh" and branch == "ready" and direction == "report")]


@pytest.mark.parametrize("message_sources,branch,direction,size", WIRE_CASES,
    indirect=["message_sources"], ids=[f"{encoding}-{size}-{direction}-{branch}"
                                      for encoding, branch, direction, size in WIRE_CASES])
def test_decoder_wire_limit_keeps_true_ancestry_and_stopped_worker(message_sources, branch, direction, size):
    encoding, ready, trained, parent_state = message_sources
    source = ready if branch == "ready" else trained
    _, jobs, repository, _ = source
    run_id = f"msg-{branch}-{direction}-{encoding}-{size}"
    token, store, context, preserved = start_child(source, run_id)
    root = jobs / run_id
    upstream = context.inputs["coefficients"]
    progress, weights = snapshot(root / "checkpoints"), upstream.local_path().read_bytes()
    succeeded = False
    try:
        request = NodeExecutionRequest(request_id=f"{run_id}:{context.stage_id}:{context.node_id}",
                                       envelope=context.envelope, runtime=context.runtime)
        registry = NodeRunnerRegistry()
        registry.register(FunctionNodeRunner("PODDecoder", encoded_decoder))
        executor = NodeProcessExecutor(timeout_seconds=30)
        if size == 2097153:
            with pytest.raises(NodeExecutionError, match="RecoveryStopUnverifiedError|exceeds budget"):
                executor.execute(registry, request, observer=store)
            assert not (root / "onnx/blackbox_step.onnx").exists() and not (root / "card.json").exists()
        else:
            result = executor.execute(registry, request, observer=store)
            assert result.output_artifacts["reconstructed_field"].format == "onnx"
            assert (root / "card.json").is_file()
            succeeded = True
        audit = json.loads((root / "message-limit-observation.json").read_text("utf-8"))
        assert audit["slot_released"] is True and audit["messages"]
        for message in audit["messages"]:
            assert message["bytes"] == size and message["same_value"] is True
            assert message["contains_chinese"] is (encoding == "zh")
            if encoding == "zh":
                # At +1 byte this is still fewer than 2MiB Python characters:
                # a character-count check would wrongly accept the message.
                assert message["characters"] < 2097152
            else:
                assert message["characters"] == size
        assert all(snapshot(jobs / name) == files for name, files in preserved.items())
        assert snapshot(root / "checkpoints") == progress
        assert upstream.local_path().read_bytes() == weights
        assert json.loads(store._path(context).read_text("utf-8"))["status"] == ("succeeded" if succeeded else "failed")
        journal = repository.get_run(run_id)[authority.FIELD]
        assert journal["processes"][request.request_id]["state"] == "stopped"
        state = torch.load(next((root / "checkpoints/in_progress").glob("*.pt")),
                           map_location="cpu", weights_only=True)["ordinary_state"]
        assert state["completed_epoch"] == 2
        if branch == "lineage":
            for key in ("model_state_dict", "best_state_dict", "optimizer_state_dict", "torch_rng_state", "sampler_state"):
                torch.testing.assert_close(state[key], parent_state[key], rtol=0, atol=0)
            assert state["history"] == parent_state["history"]
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run(run_id), "status": "succeeded" if succeeded else "failed"})
