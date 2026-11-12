"""Internal owned SAC node spawn and stage observation, not HTTP admission."""

import re
from copy import deepcopy
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeRunnerRegistry,
    NodeRuntimeResources,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.sac_candidate_node import execute_sac_candidate
from dsnnml.service.sac_candidate_order import CONTRACT, _digest
from dsnnml.service.sac_parent_authority import inspect_sac_parent_files
from dsnnml.service.stage_manifest import StageManifestStore


class _GuardedStages(StageManifestStore):
    def __init__(self, root, recheck):
        super().__init__(root)
        self._recheck = recheck

    def succeeded(self, context, result):
        self._recheck()
        super().succeeded(context, result)


def dispatch_sac_candidate_node(repository, jobs_root, job_id, *, cancellation_token=None, timeout_seconds=120):
    """Execute an already running, lifecycle-owned candidate in a real spawn.

    Never create an order/Run or transition its status. Caller remains responsible
    for terminal states, publication quarantine and final delivery acceptance.
    Ordinary SAC registration and the public graph compiler are unchanged.
    """
    if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", job_id):
        raise ValueError("invalid SAC candidate Run ID")
    root = Path(jobs_root).absolute() / job_id
    current = deepcopy(repository.get_run_with_order(job_id))
    run, order = current["run"], current["order"]
    if (run.get("job_id") != job_id or run.get("status") != "running" or run.get("device") != "cpu"
            or run.get("internal_execution_contract") != CONTRACT or run.get("order_id") != order.get("order_id")
            or root.resolve() != root or not root.is_dir()):
        raise ValueError("SAC spawn requires an owned running CPU candidate")
    graph = ModelGraph.from_dict(order["recipe_snapshot"])
    if len(graph.nodes) != 1 or graph.nodes[0].component != "SACAgent":
        raise ValueError("SAC spawn requires one candidate node")
    node = graph.nodes[0]
    spec = node.parameters["incremental"]
    if spec.get("contract") != CONTRACT:
        raise ValueError("invalid SAC candidate dispatch contract")
    parent_id = spec["parent_job_id"]
    files = inspect_sac_parent_files(repository, root.parent, parent_id)
    parent = deepcopy(repository.get_run_with_order(parent_id))

    def recheck():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("sac_candidate_stage_authority")
        if (repository.get_run_with_order(job_id) != current or repository.get_run_with_order(parent_id) != parent
                or inspect_sac_parent_files(repository, root.parent, parent_id) != files):
            raise ValueError("SAC authority/artifacts changed before stage completion")

    recheck()
    fingerprint = _digest({"contract": CONTRACT, "order": order})
    source = ArtifactRef.from_value(order["data_bindings"][node.node_id + ".environment"])
    envelope = NodeExecutionEnvelope(graph_id=graph.graph_id, component="SACAgent", node_id=node.node_id,
        stage_id=ExecutionPlanner.build(graph).stages[0].stage_id, inputs={"environment": source},
        input_ports=node.input_ports, output_ports=node.output_ports, parameters=deepcopy(node.parameters),
        execution_fingerprint=fingerprint)
    runtime = NodeRuntimeResources.from_local_workspace(job_id, root, device="cpu", metadata={"executor": "node_process"})
    request = NodeExecutionRequest(request_id=job_id + ":sac-candidate", envelope=envelope, runtime=runtime)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("SACAgent", execute_sac_candidate))
    observer = _GuardedStages(root / "stages", recheck)
    return NodeProcessExecutor(timeout_seconds=timeout_seconds).execute(registry, request,
        observer=observer, cancellation_token=cancellation_token)
