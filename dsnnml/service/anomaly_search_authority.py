"""Transformer search contexts derived only from service-authoritative orders."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.initialization import execution_config_digest
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.anomaly_search_plan import plan_anomaly_search
from dsnnml.service.node_runner import (
    NodeExecutionContext,
    NodeExecutionEnvelope,
    NodeRuntimeResources,
)
from dsnnml.service.search_run_authority import inspect_search_run_lineage
from dsnnml.service.stage_manifest import stage_fingerprint


def reconstruct_anomaly_search_contexts(repository, jobs_root, run_id, *, source_only=False, active_context=None,
                                        root_execution=False, allow_canceling=False):
    """Read-only authority observation; no worker-exit or execution permit.

    Recipe, bindings and current runner contract determine the fingerprint.
    Search journals and caller-supplied payloads never determine the recipe.
    """
    if source_only and active_context is not None:
        raise ValueError("Transformer source preview cannot admit active execution")
    authority = inspect_search_run_lineage(repository, jobs_root, run_id,
        component="TransformerAnomalyDetector", source_only=source_only, root_execution=root_execution,
        allow_canceling=allow_canceling)
    contexts = {}
    for record in authority["records"]:
        run, order = record["run"], record["order"]
        graph = ModelGraph.from_dict(order["recipe_snapshot"])
        profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
        node = graph.nodes[0]
        bindings = order.get("data_bindings")
        if not isinstance(bindings, dict) or set(bindings) != {node.node_id + ".training_data"}:
            raise ValueError("Transformer authoritative data bindings differ")
        inputs = {"training_data": ArtifactRef.from_value(bindings[node.node_id + ".training_data"])}
        fingerprint = stage_fingerprint(profile, node.component, node_id=node.node_id, inputs=inputs,
            execution_parameters={**order.get("delivery_options", {}), "__anomaly_execution_contract__": "3.0"},
            config_digest=execution_config_digest(profile, order))
        envelope = NodeExecutionEnvelope.from_plan(graph, profile.plan, node.node_id,
            inputs=inputs, execution_fingerprint=fingerprint)
        runtime = NodeRuntimeResources.from_local_workspace(run["job_id"], Path(jobs_root) / run["job_id"],
            device="cpu", metadata={"executor": "node_process", "resume_source_run_id": run.get("source_job_id", ""),
                                    "defer_anomaly_checkpoint_cleanup": True})
        context = NodeExecutionContext(component=node.component, node_id=node.node_id, stage_id=envelope.stage_id,
            inputs=inputs, execution_fingerprint=fingerprint, envelope=envelope, runtime=runtime,
            request_id=f"{run['job_id']}:{envelope.stage_id}:{node.node_id}")
        plan_anomaly_search(context)
        contexts[run["job_id"]] = context
    expected = contexts[run_id]
    if active_context is not None and (
            active_context.payload != expected.payload
            or active_context.envelope is None or active_context.envelope.to_dict() != expected.envelope.to_dict()
            or active_context.runtime is None or active_context.runtime.to_dict() != expected.runtime.to_dict()
            or active_context.parameters != expected.parameters or active_context.inputs != expected.inputs
            or active_context.execution_fingerprint != expected.execution_fingerprint
            or active_context.component != expected.component or active_context.node_id != expected.node_id
            or active_context.stage_id != expected.stage_id or active_context.request_id != expected.request_id):
        raise ValueError("active Transformer execution differs from service authority")
    authority["recheck"]()
    return {"contexts": contexts, "records": authority["records"], "recheck": authority["recheck"],
            "resume_authorized": False,
            "pending_checks": ["stopped_workers", "source_journals", "checkpoint_payload", "persistent_budget"]}


def inspect_anomaly_stopped_sources(repository, jobs_root, run_id, *, source_only=False, active_context=None):
    """Bracket authoritative lineage, failed stages and parent-owned exits.

    Conservative elapsed bounds include process startup. This observation is
    read-only; transaction reservation and failed-preview debit remain separate.
    """
    from dsnnml.service.anomaly_search_supervision import inspect_anomaly_failure
    from dsnnml.service.cnn_search_exit_evidence import _object, _read
    from dsnnml.service.node_runner import NodeExecutionRequest

    authority = reconstruct_anomaly_search_contexts(repository, jobs_root, run_id,
        source_only=source_only, active_context=active_context)
    def observe():
        authority["recheck"]()
        sources = {}
        for identifier, context in authority["contexts"].items():
            if identifier == run_id and not source_only:
                continue
            request = NodeExecutionRequest(request_id=context.request_id, envelope=context.envelope, runtime=context.runtime)
            root = context.runtime.local_workspace()
            name = hashlib.sha256((context.stage_id + "\0" + context.node_id).encode()).hexdigest()[:20]
            raw = _read(root / "stages" / (name + ".json"), 2 * 1024 * 1024)
            stage = json.loads(raw, object_pairs_hook=_object)
            expected = dict(status="failed", component=context.component, node_id=context.node_id,
                stage_id=context.stage_id, execution_fingerprint=context.execution_fingerprint, cache_reusable=False,
                execution_request_id=context.request_id, execution_envelope=context.envelope.to_dict(),
                inputs={key: ref.to_dict() for key, ref in context.inputs.items()},
                execution_runtime={"run_id": identifier, "device": "cpu", "executor": "node_process"})
            if not isinstance(stage, dict) or any(stage.get(key) != value for key, value in expected.items()):
                raise ValueError("Transformer failed stage differs from authoritative execution")
            receipt = inspect_anomaly_failure(request)
            sources[identifier] = {"stage_sha256": hashlib.sha256(raw).hexdigest(), "receipt": receipt,
                "charged_elapsed_seconds": receipt["inherited_elapsed_seconds"] + receipt["elapsed_seconds_upper_bound"]}
        for identifier, evidence in sources.items():
            context = authority["contexts"][identifier]
            parent = context.runtime.metadata.get("resume_source_run_id")
            receipt = evidence["receipt"]
            if not parent:
                if receipt["recovery_sha256"] is not None or receipt["inherited_elapsed_seconds"] != 0:
                    raise ValueError("Transformer root cannot inherit recovery budget")
                continue
            if parent not in sources or receipt["recovery_sha256"] is None:
                raise ValueError("Transformer ancestor recovery evidence missing")
            raw = _read(context.runtime.local_workspace() / "anomaly-search/recovery.json", 2 * 1024 * 1024)
            recovered = json.loads(raw, object_pairs_hook=_object)
            previous = sources[parent]
            if (hashlib.sha256(raw).hexdigest() != receipt["recovery_sha256"]
                    or recovered.get("source_run_id") != parent
                    or recovered.get("progress_sha256") != previous["receipt"]["journal_sha256"]
                    or receipt["inherited_elapsed_seconds"] < previous["charged_elapsed_seconds"]):
                raise ValueError("Transformer inherited budget differs from supervised ancestor")
        authority["recheck"]()
        return sources
    initial = observe()
    def recheck():
        if observe() != initial:
            raise ValueError("Transformer stopped-source evidence changed")
    recheck()
    return {"contexts": authority["contexts"], "records": authority["records"],
            "sources": deepcopy(initial), "recheck": recheck, "resume_authorized": False,
            "pending_checks": ["checkpoint_payload", "persistent_preview_debit", "transactional_retry_reservation"]}


def preview_authoritative_anomaly_recovery(repository, jobs_root, source_id, *, cancellation_token=None):
    """Internal synchronous numerical preview using supervised budget evidence.

    Must be run inside a bounded worker before public exposure. Any failed
    preview also needs a persistent debit in the future admission adapter.
    """
    from dsnnml.service.anomaly_search_preview import _progress, preview_recovery

    authority = inspect_anomaly_stopped_sources(repository, jobs_root, source_id, source_only=True)
    context = authority["contexts"][source_id]
    root = context.runtime.local_workspace() / "anomaly-search"
    raw = _progress(root / "progress.json")
    evidence = authority["sources"][source_id]
    if hashlib.sha256(raw).hexdigest() != evidence["receipt"]["journal_sha256"]:
        raise ValueError("Transformer supervised progress changed before numerical preview")
    state = json.loads(raw)
    result = preview_recovery(context, root, state["dataset_sha256"], source_run_id=source_id,
        source_status="failed", charged_elapsed_seconds=evidence["charged_elapsed_seconds"],
        cancellation_token=cancellation_token)
    authority["recheck"]()
    return {**authority, "preview": result,
            "pending_checks": ["persistent_preview_debit", "transactional_retry_reservation", "execution_recheck"]}
