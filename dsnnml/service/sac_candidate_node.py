"""Owned SAC candidate node handler for the dedicated lifecycle."""

from copy import deepcopy

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.domain.sac_semantics import validate_control_semantics
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.sac_candidate_order import CONTRACT, _digest
from dsnnml.service.sac_parent_authority import inspect_sac_parent_files


def execute_sac_candidate(context):
    import hashlib

    import onnx  # noqa: F401 -- native import order

    from dsnnml.service.candidate_parent import _read_file
    from dsnnml.service.sac_candidate_training import train_sac_candidate_run
    from dsnnml.service.sac_execution import publish_sac_result
    from dsnnml.training.sac_offline import load_control_environment_bytes

    runtime = context.runtime
    if (runtime is None or runtime.device != "cpu" or context.component != "SACAgent"
            or context.envelope is None or set(context.inputs) != {"environment"}):
        raise ValueError("SAC candidate node requires an explicit owned CPU envelope")
    root = runtime.local_workspace().absolute()
    if root.name != runtime.run_id or root.resolve() != root:
        raise ValueError("SAC candidate node workspace identity differs")
    repository = ReadOnlyRunRepository(root.parent / "control_plane.sqlite3")
    current = deepcopy(repository.get_run_with_order(runtime.run_id))
    order, run = current["order"], current["run"]
    node = order["recipe_snapshot"]["nodes"][0]
    spec = node["parameters"]["incremental"]
    artifact = ArtifactRef.from_value(order["data_bindings"][node["node_id"] + ".environment"])
    fingerprint = _digest({"contract": CONTRACT, "order": order})
    stage_id = ExecutionPlanner.build(ModelGraph.from_dict(order["recipe_snapshot"])).stages[0].stage_id
    if (run.get("status") != "running" or run.get("internal_execution_contract") != CONTRACT
            or run.get("device") != "cpu" or context.node_id != node["node_id"]
            or context.parameters != node["parameters"] or context.inputs != {"environment": artifact}
            or context.envelope.graph_id != order["recipe_snapshot"]["graph_id"]
            or context.stage_id != stage_id or context.envelope.stage_id != stage_id
            or context.envelope.node_id != node["node_id"] or context.envelope.component != "SACAgent"
            or context.envelope.inputs != context.inputs
            or context.execution_fingerprint != fingerprint or context.envelope.execution_fingerprint != fingerprint):
        raise ValueError("SAC candidate node differs from its authoritative order")
    parent_id = spec["parent_job_id"]
    parent = deepcopy(repository.get_run_with_order(parent_id))
    files = inspect_sac_parent_files(repository, root.parent, parent_id)

    def check(point):
        if context.cancellation_token is not None:
            context.cancellation_token.raise_if_requested(point)
        if (repository.get_run_with_order(runtime.run_id) != current
                or repository.get_run_with_order(parent_id) != parent):
            raise ValueError("SAC node/parent authority changed during execution")
        if point == "sac_before_publish" and inspect_sac_parent_files(repository, root.parent, parent_id) != files:
            raise ValueError("SAC parent artifacts changed before publication")

    check("sac_candidate_node_start")
    content = _read_file(artifact.local_path(verify_checksum=False), 16 * 1024 * 1024,
                         missing_code="SAC_CANDIDATE_DATA_MISSING")
    if artifact.checksum != "sha256:" + hashlib.sha256(content).hexdigest():
        raise ValueError("SAC candidate environment changed before node execution")
    environment = load_control_environment_bytes(content)
    semantics = validate_control_semantics(artifact.metadata["control_semantics"],
        environment["A"].shape[0], environment["B"].shape[1])
    selected = []
    policy, report = train_sac_candidate_run(repository, root.parent, runtime.run_id, check=check,
                                             on_selected_weights=selected.append)
    report["control_semantics"] = semantics
    from dsnnml.service.sac_candidate_assessment import assess_sac_candidate

    def assess(model):
        return assess_sac_candidate(repository, root.parent, order, environment, model, check=check)

    return publish_sac_result(context, environment, policy, report, selected, check, assessment=assess)
