"""Read-only CPU/ONNX HPO failed-Run authority, not retry authorization."""

import hashlib
import json
import os
import re
from copy import deepcopy
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.initialization import execution_config_digest
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.cnn_search_exit_evidence import _object, _read, inspect_supervised_exit
from dsnnml.service.node_runner import NodeExecutionEnvelope, NodeExecutionRequest
from dsnnml.service.stage_manifest import stage_fingerprint


def inspect_hpo_exit_authority(repository, jobs_root, job_id):
    """Reconstruct source execution from the immutable service order twice.

    Missing/mismatched evidence fails; never search another Run or fix files.
    GPU/FMU and composed CNN sources need their own execution identities.
    """
    if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", job_id):
        raise ValueError("invalid HPO source Run")
    root = Path(jobs_root).absolute() / job_id
    if root.resolve(strict=True) != root:
        raise ValueError("redirected HPO source workspace")

    def observe():
        record = deepcopy(repository.get_run_with_order(job_id))
        if not isinstance(record, dict):
            raise ValueError("HPO source Run does not exist")
        run, order = record["run"], record["order"]
        if (run.get("job_id") != job_id or run.get("status") != "failed" or run.get("device") != "cpu"
                or run.get("order_id") != order.get("order_id") or not order.get("order_id")
                or run.get("internal_execution_contract")
                or order.get("requested_delivery_format") != "onnx"
                or run.get("delivery_options") != order.get("delivery_options", {})):
            raise ValueError("HPO source requires an owned failed ordinary CPU/ONNX Run")
        raw_order = _read(root / "order.json", 8 * 1024 * 1024)
        raw_status = _read(root / "status.json", 8 * 1024 * 1024)
        saved = json.loads(raw_status, object_pairs_hook=_object)
        if (json.loads(raw_order, object_pairs_hook=_object) != order
                or any(saved.get(k) != run.get(k) for k in (
                    "job_id", "order_id", "status", "device", "delivery_options", "internal_execution_contract",
                    "source_job_id", "root_job_id", "attempt"))):
            raise ValueError("HPO source disk replica differs from authoritative record")
        graph = ModelGraph.from_dict(order["recipe_snapshot"])
        profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
        if (len(graph.nodes) != 1 or graph.nodes[0].component != "CNNFieldEncoder"
                or not isinstance(graph.nodes[0].parameters.get("hpo"), dict)):
            raise ValueError("HPO authority requires a standalone CNN search")
        node = graph.nodes[0]
        bindings = order["data_bindings"]
        if set(bindings) != {node.node_id + ".training_data"}:
            raise ValueError("HPO source binding differs")
        inputs = {"training_data": ArtifactRef.from_value(bindings[node.node_id + ".training_data"])}
        fingerprint = stage_fingerprint(profile, "CNNFieldEncoder", node_id=node.node_id, inputs=inputs,
            execution_parameters={**order.get("delivery_options", {}), "__cnn_execution_contract__": "3.0"},
            config_digest=execution_config_digest(profile, order))
        expected = NodeExecutionEnvelope.from_plan(graph, profile.plan, node.node_id,
            inputs=inputs, execution_fingerprint=fingerprint)
        attempts = []
        for path in (root / "hpo").iterdir():
            attempts.append(path)
            if len(attempts) > 1:
                raise ValueError("ambiguous HPO source attempts")
        if len(attempts) != 1 or not re.fullmatch(r"[0-9a-f]{32}", attempts[0].name):
            raise ValueError("missing owned HPO attempt")
        request_bytes = _read(attempts[0] / "supervised-request.json", 8 * 1024 * 1024)
        request = NodeExecutionRequest.from_dict(json.loads(request_bytes, object_pairs_hook=_object))
        if (request.request_id != f"{job_id}:{expected.stage_id}:{node.node_id}"
                or request.envelope.to_dict() != expected.to_dict()
                or request.runtime.run_id != job_id or request.runtime.device != "cpu"
                or request.runtime.local_workspace().absolute() != root
                or set(request.runtime.metadata) != {"executor", "resume_source_run_id", "defer_cnn_checkpoint_cleanup"}
                or type(request.runtime.metadata.get("defer_cnn_checkpoint_cleanup")) is not bool
                or request.runtime.metadata.get("executor") != "node_process"
                or request.runtime.metadata.get("resume_source_run_id", "") != run.get("source_job_id", "")):
            raise ValueError("HPO supervised request differs from authoritative execution")
        stage_name = hashlib.sha256((expected.stage_id + "\0" + node.node_id).encode()).hexdigest()[:20]
        stage_bytes = _read(root / "stages" / (stage_name + ".json"), 2 * 1024 * 1024)
        stage = json.loads(stage_bytes, object_pairs_hook=_object)
        evidence = inspect_supervised_exit(request, attempts[0])
        if evidence['tree_exit_status'] == 'observed_empty_owned_job' and os.name != 'nt':
            raise ValueError('Windows owned Job evidence cannot qualify a different runtime platform')
        valid_stage_status = (stage.get("status") == "failed"
                              or stage.get("status") == "succeeded" and evidence.get("reported_outcome") == "succeeded"
                              or stage.get("status") == "running" and evidence.get("stop_reason") == "owner_lost"
                              and evidence['tree_exit_status'] == 'observed_empty_linux_subreaper')
        if (not valid_stage_status or stage.get("component") != "CNNFieldEncoder"
                or stage.get("node_id") != node.node_id or stage.get("stage_id") != expected.stage_id
                or stage.get("execution_fingerprint") != fingerprint or stage.get("cache_reusable") is not False
                or stage.get("execution_request_id") != request.request_id
                or stage.get("execution_envelope") != expected.to_dict()
                or stage.get("inputs") != {k: ref.to_dict() for k, ref in inputs.items()}
                or stage.get("execution_runtime") != {"run_id": job_id, "device": "cpu", "executor": "node_process"}):
            raise ValueError("HPO failed stage differs from supervised authority")
        if evidence["tree_exit_status"] not in {"observed_empty_owned_job", "observed_empty_linux_subreaper"}:
            raise ValueError("HPO source lacks an owned empty-tree observation")
        return dict(record=record, evidence=evidence, order_bytes=raw_order, status_bytes=raw_status,
                    request_bytes=request_bytes, stage_bytes=stage_bytes)

    first = observe()
    if observe() != first:
        raise ValueError("HPO source authority changed during observation")
    return {**first["evidence"], "authority_status": "verified", "order_id": first["record"]["order"]["order_id"],
            "stage_sha256": hashlib.sha256(first["stage_bytes"]).hexdigest(),
            "pending_checks": ["search_identity", "checkpoint_commit_window", "remaining_budget", "numerical_restore",
                               "retry_reservation_and_execution_recheck"]}


def _inspect_hpo_direct_files(repository, jobs_root, job_id):
    """Bracket checkpoint-byte checks with authoritative source observations."""
    from dsnnml.service.cnn_search_commit_window import inspect_search_commit_window

    before = inspect_hpo_exit_authority(repository, jobs_root, job_id)
    attempt = Path(jobs_root).absolute() / job_id / "hpo" / before["attempt"]
    raw = _read(attempt / "search-state.json", 2 * 1024 * 1024)
    if hashlib.sha256(raw).hexdigest() != before["journal_sha256"]:
        raise ValueError("HPO journal changed before checkpoint inspection")
    state = json.loads(raw, object_pairs_hook=_object)
    window = inspect_search_commit_window(attempt, state, before["elapsed_seconds_upper_bound"])
    if (inspect_search_commit_window(attempt, state, before["elapsed_seconds_upper_bound"]) != window
            or inspect_hpo_exit_authority(repository, jobs_root, job_id) != before):
        raise ValueError("HPO source changed during checkpoint inspection")
    return {**before, **window}


def inspect_hpo_recovery_files(repository, jobs_root, job_id):
    direct = _inspect_hpo_direct_files(repository, jobs_root, job_id)
    if direct['tree_exit_status'] != 'observed_empty_linux_subreaper':
        return direct
    from dsnnml.service.linux_search_lineage import observe, fingerprint
    records, proofs = observe(repository, jobs_root, job_id)
    if proofs[0] != direct or observe(repository, jobs_root, job_id) != (records, proofs):
        raise ValueError('Linux search ancestor evidence changed')
    return {**direct, 'lineage_sha256': fingerprint(records, proofs)}
