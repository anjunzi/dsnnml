# dsnnml/service/runner.py
"""
JobRunner：把一份配置跑成训练产物的「可替换执行体」。

为什么要可替换：真实训练耗时数十秒~分钟，HTTP/集成测试不应等待。把执行体抽象为
Protocol，测试注入数毫秒写出 events.jsonl + card.json 的 fake，即可在 TestClient
里全链路验证服务面（受理→后台→查询→配信）而不触发真实训练。

DefaultJobRunner 只执行完整图原生生产单，参数与数据来源由不可变快照确定。
"""

from __future__ import annotations

import re
import typing as _typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.service.node_adapter import (
    NodeAdapterContext,
    NodeExecutionAdapterRegistry,
)
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    build_local_node_execution_backends,
)
from dsnnml.service.node_executor_policy import NodeExecutorPolicy
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeExecutionResult,
    NodeRunnerRegistry,
    NodeRuntimeResources,
)
from dsnnml.service.stage_manifest import (
    StageManifestStore,
    stage_fingerprint,
)


@dataclass
class JobContext:
    """单个任务执行所需的全部上下文（路径已就位，runner 只管写产物）。"""

    job_id: str
    device: str
    job_dir: Path
    events_path: Path
    card_path: Path
    model_path: _typing.Union[Path, None] = None  # ONNX step 模型落点（runner 写入）
    delivery_options: _typing.Dict[str, Any] = field(default_factory=dict)
    extra: _typing.Dict[str, Any] = field(default_factory=dict)
    cancellation_token: _typing.Union[CancellationToken, None] = None

    def __post_init__(self) -> None:
        allowed = {"onnx_simplify", "fmu_readiness_check"}
        if set(self.delivery_options) - allowed or any(
            not isinstance(value, bool) for value in self.delivery_options.values()
        ):
            raise ValueError(
                "delivery_options accepts only boolean delivery flags; training parameters belong in the recipe"
            )


def build_production_node_runner(component: str) -> FunctionNodeRunner:
    """Build the picklable one-component registry used by child processes."""
    """Build a spawn-safe registry containing only one production handler."""
    if component == "PODIdentification":
        from dsnnml.service.pod_identification_node import execute_pod_identification

        handler = execute_pod_identification
    elif component == "PODProjection":
        from dsnnml.service.pod_projection_node import execute_pod_projection

        handler = execute_pod_projection
    elif component == "PODReducer":
        from dsnnml.service.gnn_execution import execute_pod_component

        handler = execute_pod_component
    elif component == "DMDReducer":
        from dsnnml.service.reduction_execution import execute_reduction

        handler = execute_reduction
    elif component in {"KrylovReducer", "BalancedTruncationReducer"}:
        from dsnnml.service.rom_execution import execute_rom

        handler = execute_rom
    elif component == "FieldSurrogate":
        from dsnnml.service.field_surrogate_execution import execute_field_surrogate

        handler = execute_field_surrogate
    elif component == "GNNTopologyModel":
        from dsnnml.service.gnn_execution import execute_graph_field_gnn

        handler = execute_graph_field_gnn
    elif component == "PODDecoder":
        from dsnnml.service.gnn_execution import execute_graph_field_decoder

        handler = execute_graph_field_decoder
    elif component == "LSTMBlackbox":
        from dsnnml.service.blackbox_execution import execute_graph_native_blackbox

        handler = execute_graph_native_blackbox
    elif component == "RBFLifter":
        from dsnnml.service.rbf_execution import execute_rbf_lifter

        handler = execute_rbf_lifter
    elif component == "TransformerAnomalyDetector":
        from dsnnml.service.anomaly_search_admission import execute_transformer_node

        handler = execute_transformer_node
    elif component == "ModalTruncationCompensator":
        from dsnnml.service.modal_execution import execute_modal_compensator

        handler = execute_modal_compensator
    elif component == "SACAgent":
        from dsnnml.service.sac_execution import execute_sac

        handler = execute_sac
    elif component == "JointTemporalField":
        from dsnnml.service.joint_execution import execute_joint_temporal

        handler = execute_joint_temporal
    elif component == "CNNFieldEncoder":
        from dsnnml.service.cnn_execution import execute_cnn_field

        handler = execute_cnn_field
    else:
        raise ValueError(f"component is not enabled for node process execution: {component}")
    if component in {"CNNFieldEncoder", "JointTemporalField", "SACAgent"}:
        from functools import partial

        from dsnnml.fmu.packaging import execute_optional_fmu

        handler = partial(execute_optional_fmu, handler=handler)
    return FunctionNodeRunner(component, handler)


def build_production_node_runner_registry(component: str) -> NodeRunnerRegistry:
    registry = NodeRunnerRegistry()
    registry.register(build_production_node_runner(component))
    return registry


class JobRunner(Protocol):
    """执行体协议：消费 ctx，写出 events.jsonl + card.json，返回 summary。"""

    def __call__(self, ctx: JobContext) -> _typing.Dict[str, Any]: ...


class DefaultJobRunner:
    """真实训练执行体（复用既有链路）。

    新生产单先编译 ``ModelGraph``，再按受支持的生产形状执行：
    ``LSTMBlackbox``、固定 ``FieldSurrogate``、独立 POD/DMD/Krylov/BT，
    或 ``PODReducer -> GNNTopologyModel -> PODDecoder``。不支持旧 YAML 和双模型打包。
    """

    def __init__(
        self,
        node_runners: _typing.Union[NodeRunnerRegistry, None] = None,
        node_adapters: _typing.Union[NodeExecutionAdapterRegistry, None] = None,
        executor_policy: _typing.Union[NodeExecutorPolicy, None] = None,
        execution_backends: _typing.Union[NodeExecutionBackendRegistry, None] = None,
        cnn_control_config=None,
    ):
        self._cnn_control_config = cnn_control_config
        if node_adapters is None:
            from dsnnml.service.graph_field_adapters import (
                build_graph_field_adapter_registry,
            )

            node_adapters = build_graph_field_adapter_registry()
        self._node_adapters = node_adapters
        self._executor_policy = executor_policy or NodeExecutorPolicy()
        self._enable_node_processes = node_runners is None
        self._node_runners = node_runners or NodeRunnerRegistry()
        if node_runners is None:
            for component in (
                "LSTMBlackbox",
                "FieldSurrogate",
                "PODReducer",
                "PODProjection",
                "PODIdentification",
                "DMDReducer",
                "KrylovReducer",
                "BalancedTruncationReducer",
                "GNNTopologyModel",
                "PODDecoder",
                "RBFLifter",
                "TransformerAnomalyDetector",
                "ModalTruncationCompensator",
                "CNNFieldEncoder",
                "JointTemporalField",
                "SACAgent",
            ):
                self._node_runners.register(build_production_node_runner(component))
        self._execution_backends = execution_backends or build_local_node_execution_backends(
            self._node_runners,
            build_production_node_runner_registry,
        )

    def __call__(self, ctx: JobContext) -> _typing.Dict[str, Any]:
        from dsnnml.domain.artifacts import (
            ArtifactBindingSet,
            GraphArtifactFlow,
        )
        from dsnnml.domain.execution import (
            ExecutionShape,
            GraphExecutionProfile,
        )
        from dsnnml.domain.model_graph import (
            ExecutionPlanner,
            ModelGraph,
            TrainingMode,
        )
        from dsnnml.service.blackbox_execution import (
            build_graph_native_blackbox_config,
        )

        self._check_cancellation(ctx, "runner_start")
        # A closure belongs to this invocation only, never to an order or a
        # previous call with the same local context.
        ctx.extra.pop("_strict_temporal_final_check", None)
        ctx.extra.pop("_field_inference_metadata_receipt", None)
        ctx.extra.pop("_temporal_inference_metadata_receipt", None)
        ctx.extra.pop("_cnn_temporal_inference_metadata_receipt", None)
        if "training_control" in (ctx.extra.get("production_order") or {}) and self._cnn_control_config is None:
            raise ValueError("CNN control production runner is not enabled; cannot use ordinary training")
        submitted_graph = ctx.extra.get("model_graph")
        cfg = None

        ctx.extra["stage_manifests"] = StageManifestStore(
            ctx.job_dir / "stages",
            restore_sources=list(ctx.extra.get("stage_restore_sources") or []),
            checkpoint_index=CheckpointIndex(ctx.job_dir.parent),
        )

        if not submitted_graph:
            raise ValueError("a complete production model graph is required")
        graph = ModelGraph.from_dict(submitted_graph)
        plan = ExecutionPlanner.build(graph)
        if graph.training_mode is TrainingMode.JOINT and {
            node.component for node in graph.nodes
        } != {"JointTemporalField"}:
            raise ValueError(
                "joint training is not wired into the production runner yet; "
                "use training_mode=staged"
            )
        profile = GraphExecutionProfile.compile(graph, plan)
        if profile.shape is ExecutionShape.CNN_TEMPORAL:
            from dsnnml.service.cnn_temporal_job import run_cnn_temporal_job
            from dsnnml.service.node_execution_backend import InlineNodeExecutionBackend

            backend = None if self._enable_node_processes else InlineNodeExecutionBackend(self._node_runners)
            return run_cnn_temporal_job(ctx, backend=backend)
        order = ctx.extra.get("production_order") or {}
        from dsnnml.domain.initialization import (
            execution_config_digest,
            validate_initialization,
            validate_initialization_device,
        )

        validate_initialization_device(profile, order, ctx.device)
        ctx.extra["config_digest"] = execution_config_digest(profile, order)
        initialization_policy = validate_initialization(profile, order)
        if initialization_policy == "import_onnx":
            from dsnnml.service.onnx_initialization_store import inspect_registered_order

            inspect_registered_order(ctx.job_dir.parent, profile, order)
        artifact_bindings = ArtifactBindingSet.from_raw(
            graph,
            dict(order.get("data_bindings") or {}),
        )
        ctx.extra["artifact_bindings"] = artifact_bindings
        ctx.extra["artifact_flow"] = GraphArtifactFlow(
            graph,
            artifact_bindings,
        )
        if (
            cfg is None
            and profile.shape is ExecutionShape.BLACKBOX
            and profile.graph_native_blackbox
        ):
            cfg = build_graph_native_blackbox_config(
                profile,
                artifact_bindings,
                job_id=ctx.job_id,
                job_dir=ctx.job_dir,
            )
        ctx.extra["execution_profile"] = profile
        if profile.shape is ExecutionShape.FIELD_SURROGATE:
            if profile.node_id("FieldSurrogate") is not None:
                summary = self._run_temporal_field_surrogate(cfg, ctx)
            else:
                summary = self._run_auxiliary_surrogate(cfg, ctx)
        elif profile.shape is ExecutionShape.REDUCTION:
            summary = self._run_reduction(cfg, ctx)
        elif profile.shape is ExecutionShape.TEMPORAL_FIELD:
            summary = self._run_same_grid_temporal(ctx)
        elif profile.shape is ExecutionShape.JOINT_TEMPORAL:
            summary = self._run_stateless_onnx_node(ctx, "JointTemporalField")
        elif profile.shape is ExecutionShape.SAC_SIMULATION:
            summary = self._run_stateless_onnx_node(ctx, "SACAgent")
        elif profile.shape is ExecutionShape.RECONSTRUCTION:
            summary = self._run_stateless_onnx_node(ctx, "RBFLifter")
        elif profile.shape is ExecutionShape.ANOMALY_DETECTION:
            summary = self._run_stateless_onnx_node(ctx, "TransformerAnomalyDetector")
        elif profile.shape is ExecutionShape.MODAL_COMPENSATION:
            summary = self._run_stateless_onnx_node(ctx, "ModalTruncationCompensator")
        elif profile.shape is ExecutionShape.GRID_REGRESSION:
            summary = self._run_stateless_onnx_node(ctx, "CNNFieldEncoder")
        elif profile.shape is ExecutionShape.IMAGE_CLASSIFICATION:
            from dsnnml.service.image_job import run_image_job

            summary = run_image_job(ctx, profile)
        else:
            summary = self._run_primary_blackbox(cfg, ctx)
        from dsnnml.service.run_delivery import finalize_run_delivery

        final_check = ctx.extra.get("_strict_temporal_final_check")
        if final_check is not None:
            final_check()
        delivered = finalize_run_delivery(ctx, profile, summary, initialization_policy)
        if final_check is not None:
            final_check()
        return delivered

    @staticmethod
    def _check_cancellation(ctx: JobContext, safe_point: str) -> None:
        if ctx.cancellation_token is not None:
            ctx.cancellation_token.raise_if_requested(safe_point)

    def _execute_registered_node(
        self,
        profile,
        component: str,
        ctx: JobContext,
        *,
        node_id: _typing.Union[str, None] = None,
        payload: _typing.Union[_typing.Dict[str, Any], None] = None,
        dependency_artifacts: _typing.Union[_typing.Dict[str, str], None] = None,
        runtime_metadata: _typing.Union[_typing.Dict[str, Any], None] = None,
    ) -> NodeExecutionResult:
        self._check_cancellation(ctx, f"before_stage:{component}")
        if "training_control" in (ctx.extra.get("production_order") or {}):
            from dsnnml.service.cnn_control_dispatch import execute_controlled_cnn_stage

            if component != "CNNFieldEncoder" or payload is not None or not self._enable_node_processes:
                raise ValueError("CNN control requires an isolated standalone CNN stage")
            result = execute_controlled_cnn_stage(ctx, self._cnn_control_config)
            artifact_flow = ctx.extra.get("artifact_flow")
            if artifact_flow is not None:
                artifact_flow.publish(result.node_id, result.output_artifacts)
            self._check_cancellation(ctx, "after_stage:CNNFieldEncoder")
            return result
        node_id = node_id or profile.node_id(component)
        if node_id is None:
            raise ValueError(f"component is not present in execution profile: {component}")
        artifact_flow = ctx.extra.get("artifact_flow")
        inputs = (
            artifact_flow.inputs_for_node(node_id)
            if artifact_flow is not None
            else ctx.extra["artifact_bindings"].for_node(node_id)
        )
        execution_parameters = dict(ctx.delivery_options)
        if component == "PODIdentification":
            execution_parameters["__pod_identification_contract__"] = "1.0"
            execution_parameters["__pod_identification_order__"] = ctx.extra["production_order"]["order_id"]
        if component == "PODProjection":
            execution_parameters["__pod_projection_reuse_contract__"] = "1.0"
            execution_parameters["__pod_projection_order__"] = ctx.extra["production_order"]["order_id"]
        requested_format = (ctx.extra.get("production_order") or {}).get(
            "requested_delivery_format"
        )
        if requested_format == "fmu":
            from dsnnml.fmu.reuse import environment_identity

            execution_parameters["__fmu_package_contract__"] = environment_identity()
            runtime_metadata = {**dict(runtime_metadata or {}), "requested_delivery_format": "fmu"}
        if profile.shape.value == "same_grid_temporal_v1":
            execution_parameters["__temporal_artifact_contract__"] = "2.0"
            if any("component_definition" in node.parameters for node in profile.graph.nodes):
                execution_parameters["__temporal_definition_contract__"] = "1.0"
            if runtime_metadata and "temporal_candidate" in runtime_metadata:
                execution_parameters["__temporal_candidate_contract__"] = "1.0"
                execution_parameters["__temporal_candidate_order__"] = runtime_metadata["temporal_candidate"]["candidate_id"]
            elif runtime_metadata and "temporal_training_id" in runtime_metadata:
                execution_parameters["__temporal_ordinary_epoch_contract__"] = "1.0"
                execution_parameters["__temporal_ordinary_order__"] = runtime_metadata["temporal_training_id"]
        if component == "JointTemporalField" and runtime_metadata and "joint_candidate" in runtime_metadata:
            from dsnnml.service.joint_candidate_runtime import joint_candidate_order_identity

            owned, source, digest, parameters = joint_candidate_order_identity(ctx.extra.get("production_order"))
            if (owned.graph.to_dict() != profile.graph.to_dict() or digest != ctx.extra["config_digest"]
                    or inputs != {"training_data": source} or "joint_training_id" in runtime_metadata
                    or runtime_metadata["joint_candidate"] != {
                        "candidate_id": parameters["__joint_candidate_order__"],
                        "recipe": ctx.extra["production_order"]["recipe_snapshot"]}):
                raise ValueError("joint candidate stage disagrees with its immutable order")
            execution_parameters.update(parameters)
        elif component == "JointTemporalField" and runtime_metadata and "joint_training_id" in runtime_metadata:
            execution_parameters["__joint_epoch_contract__"] = "1.0"
            execution_parameters["__joint_epoch_order__"] = runtime_metadata["joint_training_id"]
        if component == "SACAgent" and runtime_metadata and "sac_training_id" in runtime_metadata:
            execution_parameters["__sac_episode_contract__"] = "1.0"
            execution_parameters["__sac_episode_order__"] = runtime_metadata["sac_training_id"]
        if component == "FieldSurrogate":
            from dsnnml.domain.field_incremental import field_execution_parameters

            order = ctx.extra["production_order"]
            candidate_id = order["order_id"] if "incremental" in profile.graph.nodes[0].parameters else None
            execution_parameters.update(field_execution_parameters(ctx.delivery_options, candidate_id))
        if profile.graph_native_explicit_field and component in {
            "PODReducer",
            "GNNTopologyModel",
            "PODDecoder",
        }:
            # GNN inference snapshots and actual array/split identity are required.
            execution_parameters["__graph_artifact_contract__"] = "5.0"
            pod_node = next(node for node in profile.graph.nodes if node.component == "PODReducer")
            if "component_definition" in pod_node.parameters:
                execution_parameters["__derived_pod_identity_contract__"] = "1.0"
            if runtime_metadata and "gnn_candidate" in runtime_metadata:
                execution_parameters["__gnn_candidate_contract__"] = "1.0"
                execution_parameters["__gnn_candidate_order__"] = runtime_metadata["gnn_candidate"]["candidate_id"]
        if profile.graph_native_blackbox and component == "LSTMBlackbox":
            # Native inference snapshots and loaded-window identity are required;
            # completed pre-snapshot stages must not bypass their generation.
            execution_parameters["__graph_process_contract__"] = "2.0"
        if component == "TransformerAnomalyDetector":
            # Portable schema 2.0 inference snapshots bind loaded array identity.
            # Earlier completed stages must not bypass the snapshot contract.
            execution_parameters["__anomaly_execution_contract__"] = "3.0"
            runtime_metadata = {
                **dict(runtime_metadata or {}),
                "defer_anomaly_checkpoint_cleanup": (
                    ctx.extra.get("defer_anomaly_checkpoint_cleanup") is True
                ),
            }
        if component == "CNNFieldEncoder":
            # Bounded two-pass moments change floating-point reduction order.
            # Do not reuse pre-streaming stage/epoch histories after upgrade.
            execution_parameters["__cnn_execution_contract__"] = "3.0"
            runtime_metadata = {
                **dict(runtime_metadata or {}),
                "defer_cnn_checkpoint_cleanup": (
                    ctx.extra.get("defer_cnn_checkpoint_cleanup") is True
                ),
            }
        if dependency_artifacts:
            execution_parameters["__upstream_artifacts__"] = dict(
                sorted(dependency_artifacts.items())
            )
        fingerprint = stage_fingerprint(
            profile,
            component,
            node_id=node_id,
            inputs=inputs,
            execution_parameters=execution_parameters,
            config_digest=ctx.extra["config_digest"],
        )
        envelope = NodeExecutionEnvelope.from_plan(
            profile.graph,
            profile.plan,
            node_id,
            inputs=inputs,
            execution_fingerprint=fingerprint,
        )
        executor_selection = self._executor_policy.select(
            envelope,
            process_isolation_enabled=self._enable_node_processes,
            has_local_payload=payload is not None,
        )
        if "ordinary_launch_token" in ctx.extra and executor_selection.executor.value != "node_process":
            from dsnnml.service import ordinary_process_authority
            ordinary_process_authority.untracked(ctx.extra["ordinary_launch_token"])
        request = NodeExecutionRequest(
            request_id=f"{ctx.job_id}:{envelope.stage_id}:{envelope.node_id}",
            envelope=envelope,
            runtime=NodeRuntimeResources.from_local_workspace(
                ctx.job_id,
                ctx.job_dir,
                device=ctx.device,
                metadata={
                    **dict(runtime_metadata or {}),
                    "executor": executor_selection.executor.value,
                    **({"ordinary_launch_token": ctx.extra["ordinary_launch_token"]}
                       if "ordinary_launch_token" in ctx.extra else {}),
                    **({"onnx_launch_token": ctx.extra["onnx_launch_token"]}
                       if component == "CNNFieldEncoder" and "onnx_launch_token" in ctx.extra else {}),
                    **({"pod_launch_token": ctx.extra["pod_launch_token"]}
                       if component in {"PODProjection", "PODIdentification"}
                       and "pod_launch_token" in ctx.extra else {}),
                },
            ),
        )
        anomaly_search = component == "TransformerAnomalyDetector" and "hpo" in envelope.parameters
        if anomaly_search:
            from dsnnml.service.anomaly_search_admission import (
                execute_supervised_anomaly_new,
                execute_supervised_anomaly_recovery,
            )
            from dsnnml.service.node_runner import NodeExecutionContext

            repository = ctx.extra.get("order_repository")
            if repository is None or payload is not None or executor_selection.executor.value != "node_process":
                raise ValueError("Transformer search recovery requires service repository and isolated execution")
            active = NodeExecutionContext(component=component, node_id=node_id, stage_id=envelope.stage_id,
                inputs=inputs, execution_fingerprint=fingerprint, envelope=envelope, runtime=request.runtime,
                request_id=request.request_id, cancellation_token=ctx.cancellation_token)
            execute_search = (execute_supervised_anomaly_recovery if request.runtime.metadata.get("resume_source_run_id")
                              else execute_supervised_anomaly_new)
            result = execute_search(repository, ctx.job_dir.parent, active, observer=ctx.extra["stage_manifests"])
        else:
            result = self._execution_backends.execute(
                executor_selection.executor,
                request,
                observer=ctx.extra["stage_manifests"],
                payload=payload,
                cancellation_token=ctx.cancellation_token,
            )
        if artifact_flow is not None:
            artifact_flow.publish(node_id, result.output_artifacts)
        self._check_cancellation(ctx, f"after_stage:{component}")
        return result

    @staticmethod
    def _resume_source(ctx: JobContext) -> _typing.Tuple[str, _typing.Union[Path, None]]:
        """Accept only the immediate source Run under the same jobs root."""
        for raw_source in list(ctx.extra.get("run_resume_sources") or []):
            if not isinstance(raw_source, (tuple, list)) or len(raw_source) != 2:
                continue
            source_job_id, raw_path = raw_source
            if not isinstance(source_job_id, str) or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}",
                source_job_id,
            ):
                continue
            try:
                source = Path(raw_path).resolve(strict=True)
                if (
                    not source.is_dir()
                    or source.name != source_job_id
                    or source.parent != ctx.job_dir.parent.resolve()
                    or source == ctx.job_dir.resolve()
                ):
                    continue
            except (OSError, ValueError):
                continue
            return source_job_id, source
        return "", None

    def _run_primary_blackbox(self, cfg, ctx: JobContext) -> _typing.Dict[str, Any]:
        profile = ctx.extra["execution_profile"]
        payload = {"cfg": cfg, "job_context": ctx}
        runtime_metadata = None
        if profile.graph_native_blackbox:
            from dsnnml.training.config import training_config_snapshot

            payload = None
            resume_source_job_id, _resume_source_root = self._resume_source(ctx)
            model_path = ctx.model_path or (ctx.job_dir / "onnx" / "blackbox_step.onnx")
            try:
                model_relative_path = (
                    model_path.resolve().relative_to(ctx.job_dir.resolve()).as_posix()
                )
            except ValueError as exc:
                raise ValueError(
                    "LSTMBlackbox model_path must stay inside the Run workspace"
                ) from exc
            runtime_metadata = {
                "execution_shape": "graph_native_blackbox",
                "training_config": training_config_snapshot(cfg),
                "delivery_options": dict(ctx.delivery_options),
                "model_relative_path": model_relative_path,
                "resume_source_run_id": resume_source_job_id,
            }
        result = self._execute_registered_node(
            profile,
            "LSTMBlackbox",
            ctx,
            payload=payload,
            runtime_metadata=runtime_metadata,
        )
        return dict(result.outputs["summary"])

    def _run_auxiliary_surrogate(self, cfg, ctx: JobContext) -> _typing.Dict[str, Any]:
        """Execute the staged field graph through registered component runners."""
        state = self._prepare_graph_native_auxiliary_state(ctx)
        return self._run_graph_native_auxiliary_dag(state, ctx)

    def _run_graph_native_auxiliary_dag(
        self,
        state: _typing.Dict[str, Any],
        ctx: JobContext,
    ) -> _typing.Dict[str, Any]:
        """Route the explicit field graph through the generic staged DAG core."""
        from dsnnml.service.dag_executor import StagedDagExecutor

        profile = ctx.extra["execution_profile"]
        resume_source_job_id, _resume_source_root = self._resume_source(ctx)
        state["resume_source_run_id"] = resume_source_job_id

        def execute_node(node, completed):
            component = node.component
            adapter_context = NodeAdapterContext(
                node=node,
                profile=profile,
                job_context=ctx,
                state=state,
                upstream_results=completed,
            )
            try:
                spec = self._node_adapters.prepare(adapter_context)
            except KeyError as exc:
                raise ValueError(
                    "graph-native field DAG has no node execution adapter: "
                    f"{node.node_id} ({component})"
                ) from exc

            runtime_metadata = spec.runtime_metadata
            if component == "GNNTopologyModel" and resume_source_job_id:
                from dsnnml.service.pretraining_retry import upstream_failure_precluded_node

                if upstream_failure_precluded_node(_resume_source_root, profile, node.node_id):
                    runtime_metadata = dict(runtime_metadata or {})
                    runtime_metadata["resume_source_run_id"] = ""

            result = self._execute_registered_node(
                profile,
                component,
                ctx,
                node_id=node.node_id,
                dependency_artifacts=spec.dependency_artifacts,
                runtime_metadata=runtime_metadata,
            )
            completion = self._node_adapters.complete(
                adapter_context,
                result,
            )
            state["dependency_artifacts"].update(completion.dependency_artifacts)
            state["node_results"].append(result)
            return result

        outcome = StagedDagExecutor(profile.graph, profile.plan).execute(
            execute_node,
            check_cancellation=lambda safe_point: self._check_cancellation(
                ctx,
                safe_point,
            ),
        )
        import json
        import shutil

        final = outcome.output_result
        if not final.cache_hit and "inference_metadata" in final.outputs:
            ctx.extra["_field_inference_metadata_receipt"] = dict(final.outputs["inference_metadata"])
        summary = dict(final.outputs["summary"])
        summary["stage_results"] = [result.stage_result() for result in state["node_results"]]
        if final.cache_hit:
            model_path = ctx.model_path or ctx.job_dir / "onnx/blackbox_step.onnx"
            paths = {}
            for key, destination in (("onnx_step_model", model_path), ("base_card", ctx.card_path)):
                source = Path(final.artifacts[key])
                if source.resolve() != destination.resolve():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, destination)
                paths[str(source)] = str(destination)
            summary = StageManifestStore._rewrite_paths(summary, paths)
            summary["onnx_step_model"] = str(model_path)
            card = json.loads(ctx.card_path.read_text(encoding="utf-8"))
            card = StageManifestStore._rewrite_paths(card, paths)
            card["job_id"] = ctx.job_id
            card["artifacts"]["onnx_step_model"] = str(model_path)
            card["artifacts"]["event_log"] = str(ctx.events_path)
            card.setdefault("extra", {})["stage_results"] = summary["stage_results"]
            ctx.card_path.write_text(
                json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return summary

    def _run_same_grid_temporal(self, ctx: JobContext) -> _typing.Dict[str, Any]:
        import json
        import shutil

        from dsnnml.domain.temporal_design import temporal_graph_definitions
        from dsnnml.service.dag_executor import StagedDagExecutor

        profile = ctx.extra["execution_profile"]
        source = ctx.extra["artifact_bindings"].for_node(profile.node_id("PODReducer"))["snapshots"]
        model_path = ctx.model_path or ctx.job_dir / "onnx" / "blackbox_step.onnx"
        model_relative = model_path.resolve().relative_to(ctx.job_dir.resolve()).as_posix()
        results = []

        candidate_metadata = {}
        network = next(node for node in profile.graph.nodes if node.component == "LSTMBlackbox")
        order = ctx.extra.get("production_order") or {}
        if (not any("incremental" in node.parameters for node in profile.graph.nodes)
                and str(ctx.device) == "cpu" and network.parameters.get("epochs", 4) <= 256
                and network.parameters.get("batch_size", 8) <= 1024 and order.get("order_id")):
            resume_id, _ = self._resume_source(ctx)
            candidate_metadata = {"temporal_training_id": order["order_id"], "resume_source_run_id": resume_id}
        if any("incremental" in node.parameters for node in profile.graph.nodes):
            from dsnnml.service.temporal_candidate_runtime import open_prepared_temporal_candidate

            order = ctx.extra.get("production_order") or {}
            candidate_id = order.get("order_id")
            if not isinstance(candidate_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", candidate_id):
                raise ValueError("temporal candidate requires its immutable production order id")
            if order.get("requested_delivery_format", "onnx") != "onnx":
                raise ValueError("temporal candidates require ONNX delivery")
            recipe = profile.graph.to_dict()
            with open_prepared_temporal_candidate(ctx.job_dir, recipe, source.to_dict(),
                                                  check=lambda point: self._check_cancellation(ctx, point)):
                pass  # Validate even if every stage would otherwise hit a cache.
            resume_id, _ = self._resume_source(ctx)
            candidate_metadata = {"temporal_candidate": {"candidate_id": candidate_id, "recipe": recipe},
                                  "resume_source_run_id": resume_id}

        from dsnnml.service.s3_temporal_recovery import applies as strict_temporal

        strict = strict_temporal(order)
        if strict:
            from dsnnml.service.temporal_run_provenance import prepare_metadata

            if not self._enable_node_processes:
                raise ValueError("strict temporal Run requires isolated node execution")
            candidate_metadata, final_check = prepare_metadata(ctx)
            ctx.extra["_strict_temporal_final_check"] = final_check

        def execute(node, completed):
            nonlocal final_check
            runtime_metadata = candidate_metadata
            if node.component == "PODDecoder":
                runtime_metadata = dict(runtime_metadata, production_order=order)
            if not strict and node.component == "LSTMBlackbox" and candidate_metadata.get("resume_source_run_id"):
                from dsnnml.service.pretraining_retry import upstream_failure_precluded_node

                _, resume_root = self._resume_source(ctx)
                if upstream_failure_precluded_node(resume_root, profile, node.node_id):
                    runtime_metadata = dict(candidate_metadata, resume_source_run_id="")
            if strict and node.component == "PODDecoder":
                from dsnnml.service.temporal_run_provenance import pin_delivery_inputs

                pinned = pin_delivery_inputs(ctx, candidate_metadata,
                    completed[profile.node_id("LSTMBlackbox")].output_artifacts["predicted_coefficients"])
                source_check = final_check

                def verify_final_inputs():
                    source_check()
                    pinned()

                final_check = verify_final_inputs
                ctx.extra["_strict_temporal_final_check"] = final_check
            result = self._execute_registered_node(
                profile,
                node.component,
                ctx,
                node_id=node.node_id,
                runtime_metadata=runtime_metadata if strict else {
                    **runtime_metadata,
                    "execution_shape": profile.shape.value,
                    "source_artifact": source.to_dict(),
                    "data_parameters": dict(profile.graph.metadata["temporal_data"]),
                    "component_definitions": temporal_graph_definitions(profile.graph),
                    "model_relative_path": model_relative,
                },
            )
            results.append(result)
            return result

        outcome = StagedDagExecutor(profile.graph, profile.plan).execute(
            execute, check_cancellation=lambda point: self._check_cancellation(ctx, point)
        )
        final = outcome.output_result
        if not final.cache_hit and "inference_metadata" in final.outputs:
            ctx.extra["_temporal_inference_metadata_receipt"] = dict(final.outputs["inference_metadata"])
        if strict:
            final_check()
            from dsnnml.service.temporal_run_provenance import pin_delivery_output

            output_check = pin_delivery_output(ctx, final)
            inputs_check = final_check

            def verify_final_output():
                inputs_check()
                output_check()

            ctx.extra["_strict_temporal_final_check"] = verify_final_output
        # Restored artifacts may live in an imported stage directory.
        for key, destination in (("model", model_path), ("base_card", ctx.card_path)):
            source_path = Path(final.artifacts[key])
            if source_path.resolve() != destination.resolve():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source_path, destination)
        summary = dict(final.outputs["summary"])
        summary["onnx_step_model"] = str(model_path)
        summary["stages"] = [result.stage_result() for result in results]
        card = json.loads(ctx.card_path.read_text(encoding="utf-8"))
        card.update(job_id=ctx.job_id, subject_id=ctx.job_id)
        card["artifacts"]["onnx_step_model"] = str(model_path)
        card["evaluation"]["summary"]["onnx_step_model"] = str(model_path)
        ctx.card_path.write_text(
            json.dumps(card, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        return summary

    def _run_temporal_field_surrogate(
        self,
        cfg,
        ctx: JobContext,
    ) -> _typing.Dict[str, Any]:
        """Execute the fixed POD+LSTM+RBF composite production component."""
        profile = ctx.extra["execution_profile"]
        resume_source_job_id, _resume_source_root = self._resume_source(ctx)
        model_path = ctx.model_path or (ctx.job_dir / "onnx" / "field_surrogate_step.onnx")
        try:
            model_relative_path = model_path.resolve().relative_to(ctx.job_dir.resolve()).as_posix()
        except ValueError as exc:
            raise ValueError(
                "FieldSurrogate model_path must stay inside the Run workspace"
            ) from exc
        result = self._execute_registered_node(
            profile,
            "FieldSurrogate",
            ctx,
            runtime_metadata={
                "delivery_options": dict(ctx.delivery_options),
                "model_path": model_relative_path,
                "resume_source_run_id": resume_source_job_id,
                "production_order": ctx.extra["production_order"],
            },
        )
        if not result.cache_hit and "inference_metadata" in result.outputs:
            # This receipt belongs to the completed original invocation. A
            # stage import is not authority to regenerate/rebind old metadata.
            ctx.extra["_field_inference_metadata_receipt"] = dict(result.outputs["inference_metadata"])
        return dict(result.outputs["summary"])

    def _run_reduction(self, cfg, ctx: JobContext) -> _typing.Dict[str, Any]:
        """Execute one standalone data-driven reducer or model-driven ROM node."""
        import json
        import shutil

        profile = ctx.extra["execution_profile"]
        component = next(
            node.component for node in profile.graph.nodes if node.kind.value == "reduction"
        )
        metadata = None
        from dsnnml.service.s3_reduction_recovery import (
            DMD_FIELD,
            FIELD,
            ROM_FIELD,
            applies,
            applies_dmd,
            applies_rom,
        )

        source_id, _ = self._resume_source(ctx)
        if applies(ctx.extra["production_order"]) and source_id:
            metadata = {"s3_pod_source_run_id": source_id, FIELD: ctx.extra.get(FIELD)}
        elif applies_dmd(ctx.extra["production_order"]) and source_id:
            metadata = {"s3_dmd_source_run_id": source_id, DMD_FIELD: ctx.extra.get(DMD_FIELD)}
        elif applies_rom(ctx.extra["production_order"]) and source_id:
            metadata = {"s3_rom_source_run_id": source_id, ROM_FIELD: ctx.extra.get(ROM_FIELD)}
        from dsnnml.service.s3_projection_recovery import FIELD as PROJECTION_FIELD
        from dsnnml.service.s3_projection_recovery import applies as projection_applies

        if projection_applies(ctx.extra["production_order"]) and source_id:
            metadata = {"s3_projection_source_run_id": source_id, PROJECTION_FIELD: ctx.extra.get(PROJECTION_FIELD)}
        from dsnnml.service.s3_identification_recovery import FIELD as IDENTIFICATION_FIELD
        from dsnnml.service.s3_identification_recovery import applies as identification_applies

        if identification_applies(ctx.extra["production_order"]) and source_id:
            metadata = {"s3_identification_source_run_id": source_id, IDENTIFICATION_FIELD: ctx.extra.get(IDENTIFICATION_FIELD)}
        result = self._execute_registered_node(
            profile,
            component,
            ctx,
            runtime_metadata=metadata,
        )
        # Finalization may add contract/acceptance fields to the public card.
        # Never modify the immutable card covered by the stage digest.
        expected = {
            "bundle": ctx.job_dir / "bundle" / "reduction_bundle.zip",
            "card": ctx.card_path,
        }
        for name, destination in expected.items():
            source = Path(result.artifacts[name])
            if source.resolve() != destination.resolve():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
        card = json.loads(ctx.card_path.read_text(encoding="utf-8"))
        card.update(job_id=ctx.job_id, subject_id=ctx.job_id)
        artifacts = card.setdefault("artifacts", {})
        artifacts["reduction_bundle"] = str(expected["bundle"])
        for name in ("checkpoint", "report"):
            if name in result.artifacts:
                artifacts[name] = str(result.artifacts[name])
        if "matrices" in result.artifacts:
            artifacts["rom_matrices"] = str(result.artifacts["matrices"])
        ctx.card_path.write_text(
            json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        summary = dict(result.outputs["summary"])
        summary["bundle"] = str(expected["bundle"])
        if metadata is not None:
            summary.update(recovery_mode="completed_stage_only", resume_source_job_id=source_id)
        return summary

    def _run_joint_candidate_order(self, ctx: JobContext) -> _typing.Dict[str, Any]:
        """Internal order-to-node integration; public __call__ admission stays closed.

        Do not expose a request flag to enter here. JobManager authority, retry
        admission and HTTP submission must be implemented before routing orders.
        """
        from dsnnml.domain.artifacts import GraphArtifactFlow
        from dsnnml.service.joint_candidate_runtime import prepare_joint_candidate_runtime
        from dsnnml.service.run_delivery import finalize_run_delivery

        prepared = prepare_joint_candidate_runtime(ctx)
        if ctx.model_path is None:
            ctx.model_path = ctx.job_dir / "onnx/blackbox_step.onnx"
        ctx.extra.update(execution_profile=prepared.profile, config_digest=prepared.config_digest,
            artifact_bindings=prepared.bindings,
            artifact_flow=GraphArtifactFlow(prepared.profile.graph, prepared.bindings),
            stage_manifests=StageManifestStore(ctx.job_dir / "stages"))
        result = self._execute_registered_node(prepared.profile, "JointTemporalField", ctx,
            runtime_metadata=prepared.metadata)
        return finalize_run_delivery(ctx, prepared.profile, dict(result.outputs["summary"]), "runtime_policy")

    def _run_stateless_onnx_node(self, ctx: JobContext, component: str) -> _typing.Dict[str, Any]:
        """Execute and restore the delivery of a standalone stateless ONNX node."""
        import json
        import shutil

        profile = ctx.extra["execution_profile"]
        runtime_metadata = None
        if component == "RBFLifter":
            from dsnnml.service.s3_rbf_recovery import FIELD, SOURCE, applies

            source_id, _ = self._resume_source(ctx)
            if applies(ctx.extra.get("production_order") or {}) and source_id:
                runtime_metadata = {SOURCE: source_id, FIELD: ctx.extra.get(FIELD)}
        if component in {"TransformerAnomalyDetector", "CNNFieldEncoder", "ModalTruncationCompensator"}:
            resume_source_job_id, _resume_source_root = self._resume_source(ctx)
            runtime_metadata = {"resume_source_run_id": resume_source_job_id}
            if component == "TransformerAnomalyDetector" and "s3_input_binding" in (ctx.extra.get("production_order") or {}):
                # Only authoritative service-owned S3 orders select this rule;
                # legacy local anomaly training retains its existing policy.
                runtime_metadata["s3_strict_resume"] = True
            if component == "CNNFieldEncoder" and (ctx.extra.get("production_order") or {}).get("initialization_policy") == "import_onnx":
                from copy import deepcopy

                runtime_metadata["onnx_initialization_order"] = deepcopy(ctx.extra["production_order"])
        if component == "JointTemporalField" and str(ctx.device) == "cpu":
            order = ctx.extra.get("production_order") or {}
            if order.get("order_id"):
                resume_source_job_id, _ = self._resume_source(ctx)
                runtime_metadata = {"resume_source_run_id": resume_source_job_id, "joint_training_id": order["order_id"]}
        if component == "SACAgent" and ("component_definition" in profile.graph.nodes[0].parameters
                or (str(ctx.device) == "cpu" and (ctx.extra.get("production_order") or {}).get("order_id"))):
            order = ctx.extra.get("production_order") or {}
            if str(ctx.device) != "cpu" or not order.get("order_id"):
                raise ValueError("SAC recovery requires an owned CPU order")
            resume_source_job_id, _ = self._resume_source(ctx)
            runtime_metadata = {"resume_source_run_id": resume_source_job_id, "sac_training_id": order["order_id"]}
        result = self._execute_registered_node(
            profile,
            component,
            ctx,
            runtime_metadata=runtime_metadata,
        )
        summary = dict(result.outputs["summary"])
        if not result.cache_hit:
            return summary

        model_path = ctx.model_path or (ctx.job_dir / "onnx" / "blackbox_step.onnx")
        copies = {
            "model": model_path,
            "base_card": ctx.card_path,
        }
        if "fmu" in result.artifacts:
            copies["fmu"] = ctx.job_dir / "fmu/model.fmu"
            if component == "CNNFieldEncoder":
                copies["checkpoint"] = ctx.job_dir / "cnn/cnn_field.pt"
                copies["report"] = ctx.job_dir / "cnn/report.json"
        for name, destination in copies.items():
            source = Path(result.artifacts[name])
            if source.resolve() != destination.resolve():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
        card = json.loads(ctx.card_path.read_text(encoding="utf-8"))
        if "fmu" in copies:
            card = StageManifestStore._rewrite_paths(
                card,
                {
                    str(result.artifacts[name]): str(destination)
                    for name, destination in copies.items()
                },
            )
        card["job_id"] = ctx.job_id
        card["subject_id"] = ctx.job_id
        card["artifacts"]["onnx_step_model"] = str(model_path)
        if "fmu" in copies:
            card["artifacts"]["fmu"] = str(copies["fmu"])
        ctx.card_path.write_text(
            json.dumps(card, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        summary["onnx_step_model"] = str(model_path)
        if component == "RBFLifter" and runtime_metadata is not None:
            summary.update(recovery_mode="completed_stage_only", resume_source_job_id=source_id)
        return summary

    def _prepare_graph_native_auxiliary_state(
        self,
        ctx: JobContext,
    ) -> _typing.Dict[str, Any]:
        import torch

        from dsnnml.service.gnn_execution import (
            build_graph_native_field_snapshot,
        )
        from dsnnml.training.constraint_registry import build_field_constraints

        profile = ctx.extra["execution_profile"]
        network = next(node for node in profile.graph.nodes if node.component == "GNNTopologyModel")
        if "incremental" in network.parameters:
            from dsnnml.service.gnn_candidate_runtime import prepare_candidate_field_state

            return prepare_candidate_field_state(ctx, profile)
        snapshot = build_graph_native_field_snapshot(
            profile,
            ctx.extra["artifact_bindings"],
        )
        row_count = snapshot.conditions.shape[0]
        n_train = int(row_count * snapshot.train_ratio)
        n_val = int(row_count * snapshot.val_ratio)
        generator = torch.Generator().manual_seed(snapshot.split_seed)
        order = torch.randperm(row_count, generator=generator)
        train_rows = order[:n_train]
        val_rows = order[n_train : n_train + n_val]
        holdout_rows = order[n_train + n_val :]
        conditions = snapshot.conditions
        fields = snapshot.fields
        constraint_bundle = build_field_constraints(
            snapshot.pinn,
            n_rings=snapshot.n_rings,
            n_sectors=snapshot.n_sectors,
            device=ctx.device,
        )
        return {
            "cfg": None,
            "job_context": ctx,
            "epochs": snapshot.epochs,
            "node_results": [],
            "dependency_artifacts": {},
            "aux": None,
            "cond_vars": snapshot.condition_variables,
            "field_vars": snapshot.field_variables,
            "n_rings": snapshot.n_rings,
            "n_sectors": snapshot.n_sectors,
            "gnn_parameters": {
                "n_vars": snapshot.n_vars,
                "hidden_dim": snapshot.hidden_dim,
                "n_layers": snapshot.n_layers,
                "dropout": snapshot.dropout,
                "aggregator": snapshot.aggregator,
                "n_heads": snapshot.n_heads,
                "attn_leaky_slope": snapshot.attn_leaky_slope,
            },
            "pod_n_modes": snapshot.n_modes,
            "pod_energy_threshold": snapshot.energy_threshold,
            **({"pod_component_definition": snapshot.pod_definition} if snapshot.pod_definition is not None else {}),
            "lr": snapshot.lr,
            "patience": snapshot.patience,
            "job_id": ctx.job_id,
            "subject_id": profile.graph.graph_id,
            "subject_name": profile.graph.name,
            "architecture": "GNNTopologyModel",
            "data_source": str(snapshot.source_path),
            "data_loader": "npz",
            "source_artifact_id": snapshot.source_artifact_id,
            "fmu_step_ms": snapshot.fmu_step_ms,
            "constraint_bundle": constraint_bundle,
            "pinn_on": constraint_bundle.enabled,
            "c_tr_d": conditions[train_rows].to(ctx.device),
            "c_val_d": conditions[val_rows].to(ctx.device),
            "c_ho": conditions[holdout_rows],
            "f_tr": fields[train_rows],
            "f_val_d": fields[val_rows].to(ctx.device),
            "f_ho": fields[holdout_rows],
            "split": {
                "train": len(train_rows),
                "validation": len(val_rows),
                "holdout": len(holdout_rows),
                "seed": snapshot.split_seed,
            },
        }
