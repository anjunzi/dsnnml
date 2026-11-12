"""Trusted internal CNN control dispatch; not public order admission.

The caller reserved the request digest; dispatch independently reconstructs it.
Registry/qualification locations belong to service configuration. This
module owns start-clock and stopped-tree settlement wiring, not business state.
"""

from copy import deepcopy
from functools import partial

from dsnnml.service.cnn_control import execute_qualified_cnn_control
from dsnnml.service.cnn_control_authority import (
    reconstruct_control_attempt,
    reconstruct_control_request,
)
from dsnnml.service.cnn_control_budget import settle_control_budget
from dsnnml.service.cnn_control_budget_clock import start_control_budget_clock
from dsnnml.service.cnn_control_budget_exit import persist_control_budget_exit
from dsnnml.service.cnn_control_qualification import inspect_qualified_control_policy
from dsnnml.service.node_runner import FunctionNodeRunner, NodeExecutionRequest, NodeRunnerRegistry
from dsnnml.service.node_worker import NodeProcessExecutor


def execute_controlled_cnn_request(repository, reservation, request, plan, registry, qualifications,
                                   *, cancellation_token=None, observer=None):
    """Supervise one bound CNN attempt; unknown exits keep their reservation.

    No cache reuse: a completed-stage replay belongs to production admission,
    not a fresh budget reservation. This internal path is Windows spawn only.
    An exception before process start never fabricates a stopped-tree receipt.
    """
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("cnn_control_before_dispatch")
    reservation = deepcopy(reservation)
    request = NodeExecutionRequest.from_json(request.to_json())
    authority = reconstruct_control_attempt(repository, repository.jobs_dir, request.runtime.run_id,
                                            plan, active_request=request)
    raw = request.to_json().encode("utf-8")
    inspect_qualified_control_policy(registry, qualifications, plan)
    runners = NodeRunnerRegistry()
    runners.register(FunctionNodeRunner("CNNFieldEncoder", partial(execute_qualified_cnn_control,
        plan=plan, registry=registry, qualifications=qualifications)))
    clocks = []

    def start():
        authority["recheck"]()
        clocks.append(start_control_budget_clock(repository, reservation, request=request, plan=plan))

    def remaining():
        authority["recheck"]()
        return clocks[0]()

    def stopped(observation):
        # The clock began before authority IO. Preserve that measured cost,
        # while only the supervisor supplies the owned empty-tree observation.
        observation = {**observation, "elapsed_seconds": clocks[0].elapsed_seconds()}
        root_id = reservation["root_run_id"]
        operation_id = reservation["operation_id"]
        persist_control_budget_exit(repository, root_id, operation_id, raw, observation)
        settle_control_budget(repository, root_id, operation_id)

    context = NodeProcessExecutor._context(request, cancellation_token)
    if observer is not None:
        observer.started(context)
    try:
        result = NodeProcessExecutor(require_parent_death_containment=True).execute(runners, request,
            cancellation_token=cancellation_token, before_process_start=start,
            remaining_budget=remaining, on_process_stopped=stopped)
        if observer is not None:
            observer.succeeded(context, result)
        return result
    except Exception as error:
        if observer is not None:
            observer.failed(context, error)
        raise


def execute_controlled_cnn_stage(ctx, config):
    """Production runner seam; use authoritative order, never ordinary fallback."""
    import hashlib

    from dsnnml.domain.model_graph import ModelGraph
    from dsnnml.service.cnn_control_budget import (
        reserve_control_budget,
        reserve_remaining_control_budget,
    )
    from dsnnml.service.cnn_control_config import inspect_configured_order_control

    if ctx.cancellation_token is not None:
        ctx.cancellation_token.raise_if_requested("cnn_control_stage_before_reserve")
    repository = ctx.extra.get("order_repository")
    if repository is None:
        raise ValueError("CNN control requires service order repository")
    record = repository.get_run_with_order(ctx.job_id)
    order = ctx.extra.get("production_order")
    if (record is None or order != record["order"] or ctx.device != "cpu"
            or dict(ctx.delivery_options) != order.get("delivery_options", {})
            or ModelGraph.from_dict(ctx.extra["model_graph"]).to_dict() != ModelGraph.from_dict(order["recipe_snapshot"]).to_dict()):
        raise ValueError("CNN control job context differs from service authority")
    planned = inspect_configured_order_control(order, device=ctx.device, config=config)
    if planned is None:
        raise ValueError("CNN control stage requires declared order control")
    recovery = None
    if record["run"].get("source_job_id"):
        from dsnnml.service.cnn_control_retry_admission import inspect_registered_control_retry

        recovery = inspect_registered_control_retry(repository, ctx.job_id, config,
                                                    cancellation_token=ctx.cancellation_token)
        authority = reconstruct_control_attempt(repository, repository.jobs_dir, ctx.job_id, planned.plan)
        if authority["request"].runtime.metadata["control_source_manifest_sha256"] != record["run"]["cnn_control_recovery"]["manifest_sha256"]:
            raise ValueError("CNN control recovery source differs from registered checkpoint")
    else:
        authority = reconstruct_control_request(repository, repository.jobs_dir, ctx.job_id, planned.plan)
    request = authority["request"]
    if ctx.job_dir.resolve() != request.runtime.local_workspace():
        raise ValueError("CNN control job workspace differs")
    authority["recheck"]()
    raw = request.to_json().encode("utf-8")
    if ctx.cancellation_token is not None:
        ctx.cancellation_token.raise_if_requested("cnn_control_stage_before_reserve")
    if recovery is not None:
        recovery["recheck"]()
        reservation = reserve_remaining_control_budget(repository, record["run"]["root_job_id"], ctx.job_id,
            planned.plan, operation_id="cnn-control-retry-" + hashlib.sha256(ctx.job_id.encode()).hexdigest()[:32],
            request_sha256=hashlib.sha256(raw).hexdigest(),
            authority_observations=(recovery["attempt"],) + tuple(recovery["records"]))
    else:
        reservation = reserve_control_budget(repository, ctx.job_id, ctx.job_id, planned.plan,
            total_seconds=planned.budget_seconds, operation_id="cnn-control-root",
            request_sha256=hashlib.sha256(raw).hexdigest(), seconds=planned.budget_seconds)
    if reservation["replayed"]:
        raise ValueError("CNN control stage already reserved; recovery admission is required")
    registry, qualifications = config.sources()
    return execute_controlled_cnn_request(repository, reservation, request, planned.plan, registry, qualifications,
        cancellation_token=ctx.cancellation_token, observer=ctx.extra["stage_manifests"])
