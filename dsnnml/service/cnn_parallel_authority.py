"""Read-only service Run lineage evidence; process/file checks remain separate."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

from dsnnml.service.cnn_search_exit_evidence import _object, _read


def inspect_parallel_run_lineage(repository, jobs_root, child_id, *, source_only=False):
    """CNN adapter for shared service-authoritative Run lineage checks."""
    from dsnnml.service.search_run_authority import inspect_search_run_lineage

    return inspect_search_run_lineage(repository, jobs_root, child_id,
        component="CNNFieldEncoder", source_only=source_only)


def reconstruct_parallel_contexts(repository, jobs_root, child_id, *, active_context=None, source_only=False):
    """Build contexts only from checked service records, never search journals."""
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.initialization import execution_config_digest
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.node_runner import (
        NodeExecutionContext,
        NodeExecutionEnvelope,
        NodeRuntimeResources,
    )
    from dsnnml.service.stage_manifest import stage_fingerprint

    if source_only and active_context is not None:
        raise ValueError("parallel source preview cannot admit active execution")
    authority = inspect_parallel_run_lineage(repository, jobs_root, child_id, source_only=source_only)
    contexts = {}
    for record in authority["records"]:
        run, order = record["run"], record["order"]
        graph = ModelGraph.from_dict(order["recipe_snapshot"])
        profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
        node = graph.nodes[0]
        bindings = order.get("data_bindings")
        if not isinstance(bindings, dict) or set(bindings) != {node.node_id + ".training_data"}:
            raise ValueError("parallel authoritative data bindings mismatch")
        inputs = {"training_data": ArtifactRef.from_value(bindings[node.node_id + ".training_data"])}
        fingerprint = stage_fingerprint(profile, "CNNFieldEncoder", node_id=node.node_id, inputs=inputs,
            execution_parameters={**order.get("delivery_options", {}), "__cnn_execution_contract__": "3.0"},
            config_digest=execution_config_digest(profile, order))
        envelope = NodeExecutionEnvelope.from_plan(graph, profile.plan, node.node_id,
            inputs=inputs, execution_fingerprint=fingerprint)
        runtime = NodeRuntimeResources.from_local_workspace(run["job_id"], Path(jobs_root) / run["job_id"],
            device="cpu", metadata={"executor": "node_process", "resume_source_run_id": run.get("source_job_id", ""),
                                    "defer_cnn_checkpoint_cleanup": True})
        contexts[run["job_id"]] = NodeExecutionContext(component=node.component, node_id=node.node_id,
            stage_id=envelope.stage_id, inputs=inputs, execution_fingerprint=fingerprint, envelope=envelope,
            runtime=runtime, request_id=f"{run['job_id']}:{envelope.stage_id}:{node.node_id}")
    expected = contexts[child_id]
    if active_context is not None:
        if (active_context.envelope is None or active_context.envelope.to_dict() != expected.envelope.to_dict()
                or active_context.runtime.to_dict() != expected.runtime.to_dict()
                or active_context.request_id != expected.request_id
                or active_context.execution_fingerprint != expected.execution_fingerprint
                or active_context.component != expected.component or active_context.node_id != expected.node_id
                or active_context.stage_id != expected.stage_id or active_context.inputs != expected.inputs):
            raise ValueError("active parallel execution differs from service authority")
    authority["recheck"]()
    return {"contexts": contexts, "records": authority["records"], "recheck": authority["recheck"], "resume_authorized": False,
            "pending_checks": ["stopped_workers", "source_journals", "checkpoint_payload"]}


def inspect_parallel_stopped_sources(repository, jobs_root, child_id, *, active_context=None, source_only=False):
    """Bracket every ancestor's failed stage, supervisor receipt and journal.

    No checkpoint loading or Run mutation. The returned time bounds must still
    be charged by the recovery planner before this can authorize execution.
    """
    from dsnnml.service.cnn_parallel_execution import parallel_search_identity
    from dsnnml.service.cnn_parallel_source import inspect_parallel_source
    from dsnnml.service.cnn_parallel_supervision import _attempt, inspect_parallel_failure
    from dsnnml.service.node_runner import NodeExecutionRequest

    authority = reconstruct_parallel_contexts(repository, jobs_root, child_id,
        active_context=active_context, source_only=source_only)

    def observe():
        authority["recheck"]()
        sources = {}
        for run_id, context in authority["contexts"].items():
            if run_id == child_id and not source_only:
                continue
            request = NodeExecutionRequest(request_id=context.request_id, envelope=context.envelope,
                runtime=context.runtime)
            attempt = _attempt(request)
            if attempt is None:
                raise ValueError("parallel source has no supervised attempt")
            name = hashlib.sha256((context.stage_id + "\0" + context.node_id).encode()).hexdigest()[:20]
            raw = _read(context.runtime.local_workspace() / "stages" / (name + ".json"), 2 * 1024 * 1024)
            stage = json.loads(raw, object_pairs_hook=_object)
            expected = dict(status="failed", component=context.component, node_id=context.node_id,
                stage_id=context.stage_id, execution_fingerprint=context.execution_fingerprint, cache_reusable=False,
                execution_request_id=context.request_id, execution_envelope=context.envelope.to_dict(),
                inputs={key: ref.to_dict() for key, ref in context.inputs.items()},
                execution_runtime={"run_id": run_id, "device": "cpu", "executor": "node_process"})
            if (not isinstance(stage, dict) or stage.get("cache_reusable") is not False
                    or any(stage.get(key) != value for key, value in expected.items())):
                raise ValueError("parallel failed stage differs from authoritative execution")
            evidence = inspect_parallel_failure(request, attempt)
            journal = inspect_parallel_source(attempt, context, expected_identity=parallel_search_identity(context),
                supervised_exit=evidence)
            if journal["journal_sha256"] != evidence["journal_sha256"]:
                raise ValueError("parallel journal changed between supervisor and source checks")
            sources[run_id] = {"attempt": str(attempt), "stage_sha256": hashlib.sha256(raw).hexdigest(),
                "receipt": evidence, "journal_sha256": journal["journal_sha256"]}
        authority["recheck"]()
        return sources

    initial = observe()

    def recheck():
        if observe() != initial:
            raise ValueError("parallel stopped-source evidence changed")

    recheck()
    return {"contexts": authority["contexts"], "records": authority["records"],
            "sources": deepcopy(initial), "recheck": recheck,
            "resume_authorized": False,
            "pending_checks": ["supervised_cumulative_budget", "checkpoint_payload", "retry_execution_admission"]}
