# dsnnml/service/runner.py
"""
JobRunner：把一份配置跑成训练产物的「可替换执行体」。

为什么要可替换：真实训练耗时数十秒~分钟，HTTP/集成测试不应等待。把执行体抽象为
Protocol，测试注入数毫秒写出 events.jsonl + card.json 的 fake，即可在 TestClient
里全链路验证服务面（受理→后台→查询→配信）而不触发真实训练。

DefaultJobRunner 复用既有引擎：ConfigParser → builder → make_parquet_loaders →
Trainer(+TrainingLogger) → compute_metrics → ModelReportGenerator。与
scripts/train_from_parquet.py 同一链路，只是产物落到 job_dir。
"""

from __future__ import annotations

import re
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
    NodeExecutionContext,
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
    config_path: str
    shared_defaults_path: str
    device: str
    job_dir: Path
    events_path: Path
    card_path: Path
    model_path: Path | None = None  # ONNX step 模型落点（runner 写入）
    overrides: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    cancellation_token: CancellationToken | None = None


# 可被 overrides 覆写的字段白名单（防呆：拒绝未知 key，避免静默无效）
_ALLOWED_OVERRIDES = {
    "epochs",
    "seq_len",
    "stride",
    "batch_size",
    "source_path",
    "export_onnx",
    "simplify",
    "fmu_check",
}

# FMU 就绪性自检的步数（足够估出 p99，又不拖慢任务）
_FMU_PROBE_STEPS = 256

# ── 辅助代理轨（POD→GNN 进气畸变）默认超参 ────────────────────────
# 真实畸变 Parquet 接入前自造合成数据；epochs 可经 overrides 压小（测试用）。
_GNN_DEFAULT_EPOCHS = 400
_GNN_PATIENCE = 40
_GNN_ENERGY_THRESHOLD = 0.99
_GNN_SYNTH_TRAIN = 1000
_GNN_SYNTH_VAL = 200
_GNN_SYNTH_HOLDOUT = 200
_GNN_LATENCY_RUNS = 2000

def build_production_node_runner_registry(component: str) -> NodeRunnerRegistry:
    """Build the picklable one-component registry used by child processes."""
    """Build a spawn-safe registry containing only one production handler."""
    if component == "PODReducer":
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
        from dsnnml.service.anomaly_execution import execute_transformer_anomaly

        handler = execute_transformer_anomaly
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
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, handler))
    return registry


def _apply_overrides(cfg, overrides: dict[str, Any]) -> None:
    """把 overrides 写回 TrainingConfig（仅白名单字段）。

    用途：后端临时调参/快速冒烟，或测试压小规模，无需改 YAML。
    export_onnx / simplify 不写 cfg，由 runner 读 overrides 决定导出行为。
    """
    unknown = set(overrides) - _ALLOWED_OVERRIDES
    if unknown:
        raise ValueError(f"未知的 overrides 字段: {sorted(unknown)}")
    if "epochs" in overrides:
        cfg.training.epochs = int(overrides["epochs"])
    if "batch_size" in overrides:
        cfg.training.batch_size = int(overrides["batch_size"])
    if "source_path" in overrides:
        cfg.data_pipeline.reader.source_path = str(overrides["source_path"])
    if "seq_len" in overrides:
        sl = int(overrides["seq_len"])
        cfg.data_pipeline.windower.seq_len = sl
        cfg.model.primary.config["seq_len"] = sl
    if "stride" in overrides:
        cfg.data_pipeline.windower.stride = int(overrides["stride"])


class JobRunner(Protocol):
    """执行体协议：消费 ctx，写出 events.jsonl + card.json，返回 summary。"""

    def __call__(self, ctx: JobContext) -> dict[str, Any]: ...


class DefaultJobRunner:
    """真实训练执行体（复用既有链路）。

    新生产单先编译 ``ModelGraph``，再按受支持的生产形状执行：
    ``LSTMBlackbox``、固定 ``FieldSurrogate``、独立 POD/DMD/Krylov/BT，
    或 ``PODReducer -> GNNTopologyModel -> PODDecoder``。旧 YAML 中的
    primary/auxiliary 结构仍由 ``LegacyModelGraphAdapter`` 转换，其中双模型合并轨只用于
    存量兼容，不属于新产品的一单一模型入口。

    当前实时交付物是 ONNX；所谓 FMU 自检只验证 FMI 风格生命周期和时延，不生成 ``.fmu``。
    """

    def __init__(
        self,
        node_runners: NodeRunnerRegistry | None = None,
        node_adapters: NodeExecutionAdapterRegistry | None = None,
        executor_policy: NodeExecutorPolicy | None = None,
        execution_backends: NodeExecutionBackendRegistry | None = None,
    ):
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
            self._node_runners.register(
                FunctionNodeRunner(
                    "LSTMBlackbox",
                    self._execute_primary_blackbox_node,
                )
            )
            self._node_runners.register(
                FunctionNodeRunner(
                    "FieldSurrogate",
                    self._execute_temporal_field_surrogate_node,
                )
            )
            self._node_runners.register(FunctionNodeRunner("PODReducer", self._execute_pod_node))
            self._node_runners.register(
                FunctionNodeRunner("DMDReducer", self._execute_reduction_node)
            )
            self._node_runners.register(FunctionNodeRunner("KrylovReducer", self._execute_rom_node))
            self._node_runners.register(
                FunctionNodeRunner(
                    "BalancedTruncationReducer",
                    self._execute_rom_node,
                )
            )
            self._node_runners.register(
                FunctionNodeRunner(
                    "GNNTopologyModel",
                    self._execute_gnn_node,
                )
            )
            self._node_runners.register(
                FunctionNodeRunner("PODDecoder", self._execute_decoder_node)
            )
            self._node_runners.register(
                FunctionNodeRunner("RBFLifter", self._execute_rbf_node)
            )
            self._node_runners.register(
                FunctionNodeRunner("TransformerAnomalyDetector", self._execute_anomaly_node)
            )
            from functools import partial

            from dsnnml.fmu.packaging import execute_optional_fmu

            self._node_runners.register(
                FunctionNodeRunner("CNNFieldEncoder", partial(execute_optional_fmu, handler=self._execute_cnn_node))
            )
            from dsnnml.service.joint_execution import execute_joint_temporal

            self._node_runners.register(FunctionNodeRunner("JointTemporalField", partial(execute_optional_fmu, handler=execute_joint_temporal)))
            from dsnnml.service.sac_execution import execute_sac

            self._node_runners.register(FunctionNodeRunner("SACAgent", partial(execute_optional_fmu, handler=execute_sac)))
        self._execution_backends = execution_backends or build_local_node_execution_backends(
            self._node_runners,
            build_production_node_runner_registry,
        )

    def __call__(self, ctx: JobContext) -> dict[str, Any]:
        import json

        from dsnnml.domain.artifacts import (
            ArtifactBindingSet,
            GraphArtifactFlow,
        )
        from dsnnml.domain.delivery import (
            delivery_capability_for_profile,
            evaluate_run_delivery,
        )
        from dsnnml.domain.execution import (
            ExecutionShape,
            GraphExecutionProfile,
        )
        from dsnnml.domain.model_graph import (
            ExecutionPlanner,
            LegacyModelGraphAdapter,
            ModelGraph,
            TrainingMode,
        )
        from dsnnml.service.blackbox_execution import (
            build_graph_native_blackbox_config,
        )
        from dsnnml.tools.config_parser import ConfigParser

        self._check_cancellation(ctx, "runner_start")
        submitted_graph = ctx.extra.get("model_graph")
        cfg = None

        def parse_legacy_config():
            parser = ConfigParser(ctx.shared_defaults_path)
            result = parser.parse(ctx.config_path)
            if not result.is_valid:
                raise ValueError("配置校验失败: " + "; ".join(str(e) for e in result.errors))
            parsed = result.config
            self._check_cancellation(ctx, "config_parsed")
            parsed.job_id = parsed.job_id or ctx.job_id
            parsed.training.checkpoint_dir = str(ctx.job_dir / "checkpoints")
            return parsed

        ctx.extra["stage_manifests"] = StageManifestStore(
            ctx.job_dir / "stages",
            restore_sources=list(ctx.extra.get("stage_restore_sources") or []),
            checkpoint_index=CheckpointIndex(ctx.job_dir.parent),
        )

        if submitted_graph:
            graph = ModelGraph.from_dict(submitted_graph)
        else:
            if not ctx.config_path:
                raise ValueError("config_path is required when no model graph was submitted")
            cfg = parse_legacy_config()
            graph = LegacyModelGraphAdapter.from_training_config(cfg)
        plan = ExecutionPlanner.build(graph)
        if graph.training_mode is TrainingMode.JOINT and {node.component for node in graph.nodes} != {"JointTemporalField"}:
            raise ValueError(
                "joint training is not wired into the production runner yet; "
                "use training_mode=staged"
            )
        profile = GraphExecutionProfile.compile(graph, plan)
        if submitted_graph and profile.requires_legacy_config:
            if not ctx.config_path:
                raise ValueError(f"execution shape {profile.shape.value} requires config_path")
            cfg = parse_legacy_config()
        ctx.extra["config_digest"] = (
            self._config_digest(
                ctx.config_path,
                ctx.shared_defaults_path,
            )
            if cfg is not None and profile.requires_legacy_config
            else self._graph_digest(graph)
        )
        order = ctx.extra.get("production_order") or {}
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
        if cfg is not None:
            self._bind_blackbox_data_source(
                cfg,
                ctx,
                profile,
                artifact_bindings,
            )
        ctx.extra["execution_profile"] = profile
        if profile.shape is ExecutionShape.LEGACY_COMPOSITE:
            summary = self._run_combined(cfg, ctx)
        elif profile.shape is ExecutionShape.FIELD_SURROGATE:
            if profile.node_id("FieldSurrogate") is not None:
                summary = self._run_temporal_field_surrogate(cfg, ctx)
            else:
                summary = self._run_auxiliary_surrogate(cfg, ctx)
        elif profile.shape is ExecutionShape.REDUCTION:
            summary = self._run_reduction(cfg, ctx)
        elif profile.shape is ExecutionShape.TEMPORAL_FIELD:
            summary = self._run_same_grid_temporal(ctx)
        elif profile.shape is ExecutionShape.JOINT_TEMPORAL:
            if ctx.overrides:
                raise ValueError("joint parameters belong in the recipe, not overrides")
            summary = self._run_stateless_onnx_node(ctx, "JointTemporalField")
        elif profile.shape is ExecutionShape.SAC_SIMULATION:
            if ctx.overrides:
                raise ValueError("SAC parameters belong in the recipe, not overrides")
            summary = self._run_stateless_onnx_node(ctx, "SACAgent")
        elif profile.shape is ExecutionShape.RECONSTRUCTION:
            summary = self._run_stateless_onnx_node(ctx, "RBFLifter")
        elif profile.shape is ExecutionShape.ANOMALY_DETECTION:
            if ctx.overrides:
                raise ValueError(
                    "TransformerAnomalyDetector parameters must be set in the recipe "
                    "snapshot; per-run overrides are not supported"
                )
            summary = self._run_stateless_onnx_node(ctx, "TransformerAnomalyDetector")
        elif profile.shape is ExecutionShape.GRID_REGRESSION:
            if ctx.overrides:
                raise ValueError(
                    "CNNFieldEncoder parameters must be set in the recipe "
                    "snapshot; per-run overrides are not supported"
                )
            summary = self._run_stateless_onnx_node(ctx, "CNNFieldEncoder")
        else:
            summary = self._run_primary_blackbox(cfg, ctx)
        self._check_cancellation(ctx, "execution_complete")

        contract = {
            "contract_version": "1.0",
            "output_asset_count": 1,
            "execution_shape": profile.shape.value,
            "model_graph": graph.to_dict(),
            "execution_plan": plan.to_dict(),
        }
        delivery_capability = delivery_capability_for_profile(profile)
        delivery_status = evaluate_run_delivery(
            delivery_capability,
            requested_format=order.get("requested_delivery_format"),
            model_path=ctx.model_path,
            bundle_path=ctx.job_dir / "bundle" / "reduction_bundle.zip",
            summary=summary,
        )
        contract["delivery_capability"] = delivery_status
        summary["delivery_capability"] = delivery_status
        summary.update(contract)
        if ctx.card_path.exists():
            card = json.loads(ctx.card_path.read_text(encoding="utf-8"))
            card["model_contract"] = contract
            ctx.card_path.write_text(
                json.dumps(card, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return summary

    @staticmethod
    def _check_cancellation(ctx: JobContext, safe_point: str) -> None:
        if ctx.cancellation_token is not None:
            ctx.cancellation_token.raise_if_requested(safe_point)

    @staticmethod
    def _config_digest(*paths: str) -> str:
        import hashlib

        digest = hashlib.sha256()
        for raw_path in paths:
            path = Path(raw_path)
            digest.update(str(path.resolve()).encode("utf-8"))
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _graph_digest(graph) -> str:
        import hashlib
        import json

        canonical = json.dumps(
            graph.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def _execute_registered_node(
        self,
        profile,
        component: str,
        ctx: JobContext,
        *,
        node_id: str | None = None,
        payload: dict[str, Any] | None = None,
        dependency_artifacts: dict[str, str] | None = None,
        runtime_metadata: dict[str, Any] | None = None,
    ) -> NodeExecutionResult:
        self._check_cancellation(ctx, f"before_stage:{component}")
        node_id = node_id or profile.node_id(component)
        if node_id is None:
            raise ValueError(f"component is not present in execution profile: {component}")
        artifact_flow = ctx.extra.get("artifact_flow")
        inputs = (
            artifact_flow.inputs_for_node(node_id)
            if artifact_flow is not None
            else ctx.extra["artifact_bindings"].for_node(node_id)
        )
        execution_parameters = dict(ctx.overrides)
        requested_format = (ctx.extra.get("production_order") or {}).get("requested_delivery_format")
        if requested_format == "fmu":
            from dsnnml.fmu.reuse import environment_identity

            execution_parameters["__fmu_package_contract__"] = environment_identity()
            runtime_metadata = {**dict(runtime_metadata or {}), "requested_delivery_format": "fmu"}
        if profile.shape.value == "same_grid_temporal_v1":
            execution_parameters["__temporal_artifact_contract__"] = "1.0"
        if profile.graph_native_explicit_field and component in {
            "PODReducer",
            "GNNTopologyModel",
            "PODDecoder",
        }:
            execution_parameters["__graph_artifact_contract__"] = "3.0"
        if profile.graph_native_blackbox and component == "LSTMBlackbox":
            execution_parameters["__graph_process_contract__"] = "1.0"
        if component == "TransformerAnomalyDetector":
            # 0.1.3 adds streamed normalization and epoch state. Old completed
            # stages must not bypass this contract after a same-Run restart.
            execution_parameters["__anomaly_execution_contract__"] = "2.0"
            runtime_metadata = {
                **dict(runtime_metadata or {}),
                "defer_anomaly_checkpoint_cleanup": (
                    ctx.extra.get("defer_anomaly_checkpoint_cleanup") is True
                ),
            }
        if component == "FieldSurrogate":
            # Batched validation changes floating-point reduction order and
            # may affect best-epoch selection; do not mix old epoch history.
            execution_parameters["__field_surrogate_execution_contract__"] = "2.0"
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
                },
            ),
        )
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
    def _bind_blackbox_data_source(
        cfg,
        ctx: JobContext,
        profile,
        artifact_bindings,
    ) -> None:
        """Use one graph-bound local dataset as the blackbox source.

        Remote/object-store materialization belongs to the platform backend;
        this runtime intentionally never downloads a URI.
        """
        if "source_path" in ctx.overrides:
            return
        node_id = profile.node_id("LSTMBlackbox")
        if node_id is None:
            return
        inputs = artifact_bindings.for_node(node_id)
        if not inputs:
            return
        local_paths = []
        unresolved = []
        for port, artifact in inputs.items():
            path = artifact.local_path()
            if path is None:
                unresolved.append(port)
            else:
                local_paths.append((port, path))
        if unresolved:
            raise ValueError(
                "algorithm runtime cannot materialize remote artifact inputs: "
                + ", ".join(f"{node_id}.{port}" for port in unresolved)
            )
        if len(local_paths) != 1:
            raise ValueError(
                f"LSTMBlackbox requires exactly one local dataset binding; "
                f"received {len(local_paths)}"
            )
        cfg.data_pipeline.reader.source_path = str(local_paths[0][1])

    @staticmethod
    def _stage_context(ctx: JobContext, component: str) -> dict[str, str]:
        profile = ctx.extra.get("execution_profile")
        if profile is None:
            return {}
        return profile.event_context(component)

    @staticmethod
    def _resume_source(ctx: JobContext) -> tuple[str, Path | None]:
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

    @classmethod
    def _stage_result(
        cls,
        ctx: JobContext,
        component: str,
        **metrics: Any,
    ) -> dict[str, Any]:
        return {
            **cls._stage_context(ctx, component),
            "status": "succeeded",
            "metrics": metrics,
        }

    @staticmethod
    def _pinn_config_for(ctx: JobContext, cfg, component: str):
        profile = ctx.extra.get("execution_profile")
        if profile is None:
            return getattr(cfg.model, "pinn", None)
        target_id = profile.node_id(component)
        attached = any(
            node.kind.value == "physics_constraint"
            and node.parameters.get("target_node") == target_id
            for node in profile.graph.nodes
        )
        return getattr(cfg.model, "pinn", None) if attached else None

    # ── 旧配置兼容：主黑匣 LSTM + 辅助 POD→GNN（进气畸变）──────
    def _run_combined(self, cfg, ctx: JobContext) -> dict[str, Any]:
        """旧配置同时声明主/辅模型时，两子模型一并训练并聚合产物。

        布局：两子轨各自的 events/card 落 job_dir 下 primary/ 与 auxiliary/ 子目录；
        顶层 events.jsonl 合并两段事件流（每行带 model 标签），顶层 card.json 聚合
        两份子卡片。`/model` 端点交付主黑匣 LSTM 的有状态 ONNX step 模型，
        落常规 job_dir/onnx/blackbox_step.onnx）；辅助 reconstruct ONNX 落 auxiliary/。

        此路径只用于存量 YAML 兼容；新生产单不得依赖 primary/auxiliary 目录布局。
        """
        import dataclasses
        import json

        primary_dir = ctx.job_dir / "primary"
        aux_dir = ctx.job_dir / "auxiliary"
        primary_dir.mkdir(parents=True, exist_ok=True)
        (aux_dir / "onnx").mkdir(parents=True, exist_ok=True)

        # 主黑匣 LSTM 子轨：数据源缺失则合成；events/card 落 primary/，
        # ONNX 落常规 job_dir/onnx（供 /model 交付）。
        primary_source = self._ensure_parquet_source(cfg, ctx)
        primary_ctx = dataclasses.replace(
            ctx,
            events_path=primary_dir / "events.jsonl",
            card_path=primary_dir / "card.json",
            overrides={**ctx.overrides, "source_path": str(primary_source)},
        )
        primary_summary = self._run_primary_blackbox(cfg, primary_ctx)

        # 辅助 POD→GNN 子轨：events/card/ONNX 全落 auxiliary/，不与主轨产物相冲。
        aux_ctx = dataclasses.replace(
            ctx,
            events_path=aux_dir / "events.jsonl",
            card_path=aux_dir / "card.json",
            model_path=aux_dir / "onnx" / "reconstruct.onnx",
        )
        aux_summary = self._run_auxiliary_surrogate(cfg, aux_ctx)

        # 合并事件流（顶层 events.jsonl，每行带 model 标签；首行仍是 run_start、
        # 末行仍是 run_end，下游契约不变）。
        self._merge_events(
            ctx.events_path,
            [("primary", primary_ctx.events_path), ("auxiliary", aux_ctx.events_path)],
        )

        # 聚合卡片（顶层 card.json 含两份子卡片）。
        primary_card = json.loads(primary_ctx.card_path.read_text(encoding="utf-8"))
        aux_card = json.loads(aux_ctx.card_path.read_text(encoding="utf-8"))
        combined_card = {
            "job_id": cfg.job_id,
            "subject_id": cfg.subject_id,
            "subject_name": cfg.subject_name,
            "track": "combined",
            "architecture": aux_card.get("architecture"),
            "models": {"primary": primary_card, "auxiliary": aux_card},
        }
        ctx.card_path.write_text(
            json.dumps(combined_card, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return {
            "track": "combined",
            "primary": primary_summary,
            "auxiliary": aux_summary,
            # 顶层快捷字段：/model 交付主黑匣，故顶层 r2/onnx/fmu 取主轨口径。
            "r2": primary_summary.get("r2"),
            "onnx_step_model": primary_summary.get("onnx_step_model"),
            "fmu_ready": primary_summary.get("fmu_ready"),
            "fmu_p99_us": primary_summary.get("fmu_p99_us"),
            "auxiliary_r2": aux_summary.get("r2"),
            "auxiliary_p99_us": aux_summary.get("surrogate_p99_us"),
        }

    @staticmethod
    def _ensure_parquet_source(cfg, ctx: JobContext):
        """主轨数据源：真实 Parquet 优先，缺失则自造合成连续轨迹（畸变暂无真实数据）。"""
        src = Path(cfg.data_pipeline.reader.source_path)
        if src.is_file() and src.suffix == ".parquet":
            return src
        if src.is_dir() and any(src.glob("*.parquet")):
            return src
        from dsnnml.training.data import synth_trajectory_parquet

        return synth_trajectory_parquet(ctx.job_dir / "synthetic" / "run_0001.parquet", rows=8000)

    @staticmethod
    def _merge_events(dest: Path, sources: list[tuple[str, Path]]) -> None:
        """合并多段事件流为顶层 events.jsonl，逐行打上 model 标签。"""
        import json

        out: list[str] = []
        for model_name, src in sources:
            if not src.exists():
                continue
            for line in src.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                obj["model"] = model_name
                out.append(json.dumps(obj, ensure_ascii=False))
        dest.write_text(("\n".join(out) + "\n") if out else "", encoding="utf-8")

    # ── 主黑匣 LSTM 轨（Phase 2）────────────────────────────────
    def _run_primary_blackbox(self, cfg, ctx: JobContext) -> dict[str, Any]:
        profile = ctx.extra["execution_profile"]
        payload = {"cfg": cfg, "job_context": ctx}
        runtime_metadata = None
        if profile.graph_native_blackbox:
            from dsnnml.tools.config_parser import training_config_snapshot

            payload = None
            resume_source_job_id, _resume_source_root = self._resume_source(ctx)
            model_path = ctx.model_path or (
                ctx.job_dir / "onnx" / "blackbox_step.onnx"
            )
            try:
                model_relative_path = (
                    model_path.resolve()
                    .relative_to(ctx.job_dir.resolve())
                    .as_posix()
                )
            except ValueError as exc:
                raise ValueError(
                    "LSTMBlackbox model_path must stay inside the Run workspace"
                ) from exc
            runtime_metadata = {
                "execution_shape": "graph_native_blackbox",
                "training_config": training_config_snapshot(cfg),
                "overrides": dict(ctx.overrides),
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

    def _execute_primary_blackbox_node(
        self,
        node_context: NodeExecutionContext,
    ) -> NodeExecutionResult:
        if node_context.runtime is not None and node_context.runtime.metadata.get("execution_shape") == "same_grid_temporal_v1":
            from dsnnml.service.temporal_field_execution import execute_temporal_node

            return execute_temporal_node(node_context)
        cfg = node_context.payload["cfg"]
        ctx = node_context.payload["job_context"]
        import torch
        import torch.nn as nn

        from dsnnml.training.builder import (
            build_model,
            build_parquet_config,
            build_trainer_config,
        )
        from dsnnml.training.constraint_registry import build_blackbox_constraints
        from dsnnml.training.logger import TrainingLogger
        from dsnnml.training.metrics import compute_metrics
        from dsnnml.training.parquet_data import make_parquet_loaders
        from dsnnml.training.report import ModelReportGenerator
        from dsnnml.training.resume_checkpoint import RunCheckpointStore
        from dsnnml.training.trainer import Trainer

        _apply_overrides(cfg, ctx.overrides)

        # 数据加载器（真实 Parquet 路径，防泄露切窗）
        pq_cfg = build_parquet_config(cfg)
        train_loader, val_loader, test_loader = make_parquet_loaders(pq_cfg)

        # 建模 + 归一化统计量（先算后写回）
        torch.manual_seed(0)
        stats = build_model(cfg).compute_normalization_stats(train_loader)
        model = build_model(cfg, stats).to(ctx.device)
        out_mean, out_std = model.output_mean, model.output_std
        input_variables = [v.name for v in cfg.model.primary.input_spec.variables]
        output_variables = [v.name for v in cfg.model.primary.output_spec.variables]
        constraint_bundle = build_blackbox_constraints(
            self._pinn_config_for(ctx, cfg, "LSTMBlackbox"),
            input_variables=input_variables,
            output_variables=output_variables,
        )

        def norm_mse(m, x, y):
            yp = m(x.to(ctx.device))
            yt = y.to(ctx.device)
            data_loss = nn.functional.mse_loss((yp - out_mean) / out_std, (yt - out_mean) / out_std)
            if constraint_bundle.enabled:
                return data_loss + constraint_bundle.weight * constraint_bundle.penalty(
                    yp, x.to(ctx.device), m
                )
            return data_loss

        trainer_cfg = build_trainer_config(cfg, device=ctx.device)
        resume_store = RunCheckpointStore(
            ctx.job_dir / "checkpoints" / "in_progress",
            component=node_context.component,
            node_id=node_context.node_id,
            execution_fingerprint=node_context.execution_fingerprint,
            run_id=ctx.job_id,
            checkpoint_index=CheckpointIndex(ctx.job_dir.parent),
        )
        resume_source_job_id, resume_source_root = self._resume_source(ctx)
        with TrainingLogger(
            ctx.events_path,
            job_id=cfg.job_id,
            subject_id=cfg.subject_id,
            context=self._stage_context(ctx, "LSTMBlackbox"),
        ) as event_log:
            train_result = Trainer(trainer_cfg).fit(
                model,
                train_loader,
                val_loader,
                loss_fn=norm_mse,
                event_logger=event_log,
                cancellation_token=ctx.cancellation_token,
                resume_store=resume_store,
                resume_source_root=(
                    resume_source_root / "checkpoints" / "in_progress"
                    if resume_source_root is not None
                    else None
                ),
                resume_source_job_id=resume_source_job_id,
            )

        # 测试集评估
        self._check_cancellation(ctx, "blackbox_before_test")
        model.eval()
        preds, targets, test_inputs = [], [], []
        with torch.no_grad():
            for x, y in test_loader:
                self._check_cancellation(ctx, "blackbox_test_batch")
                preds.append(model(x.to(ctx.device)).cpu())
                targets.append(y)
                test_inputs.append(x)
        metrics = compute_metrics(torch.cat(preds), torch.cat(targets), output_variables)
        physics_residuals: dict[str, float] = {}
        if constraint_bundle.diagnostic_constraints:
            with torch.no_grad():
                physics_residuals = constraint_bundle.diagnostics(
                    torch.cat(preds).to(ctx.device),
                    torch.cat(test_inputs).to(ctx.device),
                    model,
                )
        stage_results = [
            self._stage_result(
                ctx,
                "LSTMBlackbox",
                best_epoch=train_result.best_epoch,
                best_val_loss=float(train_result.best_val_loss),
                r2=float(metrics.r2),
            )
        ]

        # ONNX 导出（你→Runtime 交付物）：训练后落 blackbox_step.onnx 到 job_dir/onnx
        onnx_path: str | None = None
        fmu_report: dict[str, Any] | None = None
        if ctx.overrides.get("export_onnx", True):
            self._check_cancellation(ctx, "blackbox_before_export")
            onnx_path = self._export_onnx(model, cfg, ctx)
            # FMU 就绪性自检：导出的 ONNX 能否在 FMU 模拟器里跑 + 延迟达标
            if ctx.overrides.get("fmu_check", True):
                fmu_report = self._fmu_readiness(onnx_path, cfg)

        # 模型卡片
        self._check_cancellation(ctx, "blackbox_before_card")
        gen = ModelReportGenerator()
        card = gen.generate(
            model=model,
            metrics=metrics,
            training_result=train_result,
            job_id=cfg.job_id,
            subject_id=cfg.subject_id,
            subject_name=cfg.subject_name,
            architecture=cfg.model.primary.architecture,
            input_variables=input_variables,
            output_variables=output_variables,
            hyperparams={
                "epochs": trainer_cfg.epochs,
                "lr": trainer_cfg.lr,
                "batch_size": pq_cfg.batch_size,
                "seq_len": pq_cfg.seq_len,
                "stride": pq_cfg.stride,
            },
            artifacts={
                "data_source": pq_cfg.source_path,
                "checkpoint": train_result.best_checkpoint_path,
                "event_log": str(ctx.events_path),
                "onnx_step_model": onnx_path,
            },
            physics={
                "pinn_enabled": constraint_bundle.enabled,
                "pinn_lambda": constraint_bundle.weight,
                "pinn_equations": constraint_bundle.equations,
                "constraint_residuals": physics_residuals,
                "constraint_warnings": constraint_bundle.warnings,
            },
            extra={
                "data_loader": "ParquetLoader",
                "fmu_readiness": fmu_report,
                "stage_results": stage_results,
                "resumed_from_epoch": train_result.resumed_from_epoch,
                "resume_status": train_result.resume_status,
                "resume_source_job_id": train_result.resume_source_job_id,
            },
        )
        gen.save(card, ctx.card_path)

        summary = {
            "track": "primary_blackbox",
            "best_epoch": train_result.best_epoch,
            "best_val_loss": float(train_result.best_val_loss),
            "r2": float(metrics.r2),
            "onnx_step_model": onnx_path,
            "fmu_ready": bool(fmu_report and fmu_report.get("ok")),
            "fmu_p99_us": (fmu_report or {}).get("p99_us"),
            "pinn_enabled": constraint_bundle.enabled,
            "pinn_equations": constraint_bundle.equations,
            "constraint_residuals": physics_residuals,
            "constraint_warnings": constraint_bundle.warnings,
            "stage_results": stage_results,
            "resumed_from_epoch": train_result.resumed_from_epoch,
            "resume_status": train_result.resume_status,
            "resume_source_job_id": train_result.resume_source_job_id,
        }
        return NodeExecutionResult(
            metrics={
                "best_epoch": train_result.best_epoch,
                "best_val_loss": float(train_result.best_val_loss),
                "r2": float(metrics.r2),
            },
            artifacts={
                key: value
                for key, value in {
                    "checkpoint": train_result.best_checkpoint_path,
                    "onnx_step_model": onnx_path,
                }.items()
                if value
            },
            outputs={"summary": summary},
        )

    # ── 辅助代理轨：POD→GNN 进气畸变拓扑代理（Phase 3）──────────
    def _run_auxiliary_surrogate(self, cfg, ctx: JobContext) -> dict[str, Any]:
        """Execute the staged field graph through registered component runners."""
        unknown = set(ctx.overrides) - _ALLOWED_OVERRIDES
        if unknown:
            raise ValueError(f"未知的 overrides 字段: {sorted(unknown)}")
        profile = ctx.extra["execution_profile"]
        state = self._prepare_auxiliary_state(cfg, ctx)
        if profile.graph_native_explicit_field:
            return self._run_graph_native_auxiliary_dag(state, ctx)
        for component in ("PODReducer", "GNNTopologyModel", "PODDecoder"):
            result = self._execute_registered_node(
                profile,
                component,
                ctx,
                payload={"state": state},
                dependency_artifacts=state["dependency_artifacts"],
            )
            if result.cache_hit and component != "PODDecoder" and not result.output_artifacts:
                self._restore_auxiliary_stage(component, state, result)
            if component != "PODDecoder":
                descriptor = self._typed_stage_state(result, component)
                state["dependency_artifacts"][component] = descriptor["checkpoint_sha256"]
            state["node_results"].append(result)
        return dict(state["node_results"][-1].outputs["summary"])

    def _run_graph_native_auxiliary_dag(
        self,
        state: dict[str, Any],
        ctx: JobContext,
    ) -> dict[str, Any]:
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

            result = self._execute_registered_node(
                profile,
                component,
                ctx,
                node_id=node.node_id,
                dependency_artifacts=spec.dependency_artifacts,
                runtime_metadata=spec.runtime_metadata,
            )
            completion = self._node_adapters.complete(
                adapter_context,
                result,
            )
            state["dependency_artifacts"].update(
                completion.dependency_artifacts
            )
            state["node_results"].append(result)
            return result

        outcome = StagedDagExecutor(profile.graph, profile.plan).execute(
            execute_node,
            check_cancellation=lambda safe_point: self._check_cancellation(
                ctx,
                safe_point,
            ),
        )
        return dict(outcome.output_result.outputs["summary"])

    def _run_same_grid_temporal(self, ctx: JobContext) -> dict[str, Any]:
        import json
        import shutil

        from dsnnml.service.dag_executor import StagedDagExecutor

        if ctx.overrides:
            raise ValueError("same-grid temporal parameters must be set in the recipe; overrides are not supported")
        profile = ctx.extra["execution_profile"]
        source = ctx.extra["artifact_bindings"].for_node(profile.node_id("PODReducer"))["snapshots"]
        model_path = ctx.model_path or ctx.job_dir / "onnx" / "blackbox_step.onnx"
        model_relative = model_path.resolve().relative_to(ctx.job_dir.resolve()).as_posix()
        results = []

        def execute(node, completed):
            result = self._execute_registered_node(profile, node.component, ctx, node_id=node.node_id,
                runtime_metadata={"execution_shape": profile.shape.value,
                                  "source_artifact": source.to_dict(),
                                  "data_parameters": dict(profile.graph.metadata["temporal_data"]),
                                  "model_relative_path": model_relative})
            results.append(result)
            return result

        outcome = StagedDagExecutor(profile.graph, profile.plan).execute(execute,
            check_cancellation=lambda point: self._check_cancellation(ctx, point))
        final = outcome.output_result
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
        ctx.card_path.write_text(json.dumps(card, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        return summary

    def _run_temporal_field_surrogate(
        self,
        cfg,
        ctx: JobContext,
    ) -> dict[str, Any]:
        """Execute the fixed POD+LSTM+RBF composite production component."""
        profile = ctx.extra["execution_profile"]
        resume_source_job_id, _resume_source_root = self._resume_source(ctx)
        model_path = ctx.model_path or (ctx.job_dir / "onnx" / "field_surrogate_step.onnx")
        try:
            model_relative_path = model_path.resolve().relative_to(ctx.job_dir.resolve()).as_posix()
        except ValueError as exc:
            raise ValueError("FieldSurrogate model_path must stay inside the Run workspace") from exc
        result = self._execute_registered_node(
            profile,
            "FieldSurrogate",
            ctx,
            runtime_metadata={
                "overrides": dict(ctx.overrides),
                "model_path": model_relative_path,
                "resume_source_run_id": resume_source_job_id,
            },
        )
        return dict(result.outputs["summary"])

    @staticmethod
    def _execute_temporal_field_surrogate_node(
        node_context: NodeExecutionContext,
    ) -> NodeExecutionResult:
        from dsnnml.service.field_surrogate_execution import (
            execute_field_surrogate,
        )

        return execute_field_surrogate(node_context)

    def _run_reduction(self, cfg, ctx: JobContext) -> dict[str, Any]:
        """Execute one standalone data-driven reducer or model-driven ROM node."""
        import json
        import shutil

        profile = ctx.extra["execution_profile"]
        component = next(
            node.component for node in profile.graph.nodes if node.kind.value == "reduction"
        )
        result = self._execute_registered_node(
            profile,
            component,
            ctx,
        )
        if result.cache_hit:
            expected = {
                "bundle": ctx.job_dir / "bundle" / "reduction_bundle.zip",
                "card": ctx.card_path,
            }
            for name, destination in expected.items():
                source = Path(result.artifacts[name])
                if source.resolve() != destination.resolve():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, destination)
                    result.artifacts[name] = str(destination)
            card = json.loads(ctx.card_path.read_text(encoding="utf-8"))
            artifacts = card.setdefault("artifacts", {})
            artifacts["reduction_bundle"] = str(expected["bundle"])
            for name in ("checkpoint", "report"):
                if name in result.artifacts:
                    artifacts[name] = str(result.artifacts[name])
            if "matrices" in result.artifacts:
                artifacts["rom_matrices"] = str(result.artifacts["matrices"])
            ctx.card_path.write_text(
                json.dumps(card, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            summary = dict(result.outputs["summary"])
            summary["bundle"] = str(expected["bundle"])
            return summary
        return dict(result.outputs["summary"])

    def _run_stateless_onnx_node(self, ctx: JobContext, component: str) -> dict[str, Any]:
        """Execute and restore the delivery of a standalone stateless ONNX node."""
        import json
        import shutil

        profile = ctx.extra["execution_profile"]
        runtime_metadata = None
        if component in {"TransformerAnomalyDetector", "CNNFieldEncoder"}:
            resume_source_job_id, _resume_source_root = self._resume_source(ctx)
            runtime_metadata = {"resume_source_run_id": resume_source_job_id}
        result = self._execute_registered_node(
            profile, component, ctx, runtime_metadata=runtime_metadata,
        )
        summary = dict(result.outputs["summary"])
        if not result.cache_hit:
            return summary

        model_path = ctx.model_path or (
            ctx.job_dir / "onnx" / "blackbox_step.onnx"
        )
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
            card = StageManifestStore._rewrite_paths(card, {
                str(result.artifacts[name]): str(destination) for name, destination in copies.items()
            })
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
        return summary

    def _prepare_auxiliary_state(self, cfg, ctx: JobContext) -> dict[str, Any]:
        from dsnnml.training.constraint_registry import build_field_constraints
        from dsnnml.training.distortion_data import synth_cond_field

        if cfg is None:
            return self._prepare_graph_native_auxiliary_state(ctx)

        aux = cfg.model.auxiliary
        if aux is None:
            raise ValueError("配置缺少 model.auxiliary，无法执行场代理")
        cond_vars = [v.name for v in aux.input_spec.variables]
        field_vars = [v.name for v in aux.output_spec.variables]
        component_cfg = aux.config or {}
        n_rings = int(component_cfg.get("n_rings", 8))
        n_sectors = int(component_cfg.get("n_sectors", 24))
        pinn = self._pinn_config_for(ctx, cfg, "GNNTopologyModel")
        constraint_bundle = build_field_constraints(
            pinn,
            n_rings=n_rings,
            n_sectors=n_sectors,
            device=ctx.device,
        )
        pinn_on = constraint_bundle.enabled
        n_tr, n_val, n_ho = (
            _GNN_SYNTH_TRAIN,
            _GNN_SYNTH_VAL,
            _GNN_SYNTH_HOLDOUT,
        )
        conds, fields = synth_cond_field(
            n_tr + n_val + n_ho,
            n_rings,
            n_sectors,
            deviation=pinn_on,
        )
        c_tr, f_tr = conds[:n_tr], fields[:n_tr]
        c_val, f_val = conds[n_tr : n_tr + n_val], fields[n_tr : n_tr + n_val]
        c_ho, f_ho = conds[n_tr + n_val :], fields[n_tr + n_val :]
        return {
            "cfg": cfg,
            "job_context": ctx,
            "epochs": int(ctx.overrides.get("epochs", _GNN_DEFAULT_EPOCHS)),
            "node_results": [],
            "dependency_artifacts": {},
            "aux": aux,
            "cond_vars": cond_vars,
            "field_vars": field_vars,
            "n_rings": n_rings,
            "n_sectors": n_sectors,
            "gnn_parameters": {
                "n_vars": int(component_cfg.get("n_vars", 1)),
                "hidden_dim": int(component_cfg.get("hidden_dim", 64)),
                "n_layers": int(component_cfg.get("n_layers", 3)),
                "dropout": float(component_cfg.get("dropout", 0.1)),
                "aggregator": str(component_cfg.get("aggregator", "sage")),
                "n_heads": int(component_cfg.get("n_heads", 8)),
                "attn_leaky_slope": float(component_cfg.get("attn_leaky_slope", 0.2)),
            },
            "pod_n_modes": None,
            "pod_energy_threshold": _GNN_ENERGY_THRESHOLD,
            "lr": 5e-3,
            "patience": _GNN_PATIENCE,
            "job_id": cfg.job_id,
            "subject_id": cfg.subject_id,
            "subject_name": cfg.subject_name,
            "architecture": aux.architecture,
            "data_source": "synthetic:distortion_data.synth_cond_field",
            "data_loader": "synthetic",
            "source_artifact_id": "",
            "fmu_step_ms": float(getattr(getattr(cfg.export, "fmu", None), "step_ms", 1) or 1),
            "constraint_bundle": constraint_bundle,
            "pinn_on": pinn_on,
            "c_tr_d": c_tr.to(ctx.device),
            "c_val_d": c_val.to(ctx.device),
            "c_ho": c_ho,
            "f_tr": f_tr,
            "f_val_d": f_val.to(ctx.device),
            "f_ho": f_ho,
        }

    def _prepare_graph_native_auxiliary_state(
        self,
        ctx: JobContext,
    ) -> dict[str, Any]:
        import torch

        from dsnnml.service.gnn_execution import (
            build_graph_native_field_snapshot,
        )
        from dsnnml.training.constraint_registry import build_field_constraints

        profile = ctx.extra["execution_profile"]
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
            "epochs": int(ctx.overrides.get("epochs", snapshot.epochs)),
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

    @staticmethod
    def _build_auxiliary_gnn(state, reducer, report):
        from dsnnml.models.gnn_topology import (
            GNNTopologyConfig,
            GNNTopologyModel,
        )

        parameters = state["gnn_parameters"]
        config = GNNTopologyConfig(
            n_rings=state["n_rings"],
            n_sectors=state["n_sectors"],
            cond_dim=len(state["cond_vars"]),
            pod_modes=report.n_modes,
            n_vars=parameters["n_vars"],
            field_dim=report.field_dim,
            input_variables=state["cond_vars"],
            output_variables=state["field_vars"],
            hidden_dim=parameters["hidden_dim"],
            n_layers=parameters["n_layers"],
            dropout=parameters["dropout"],
            aggregator=parameters["aggregator"],
            n_heads=parameters["n_heads"],
            attn_leaky_slope=parameters["attn_leaky_slope"],
        )
        return GNNTopologyModel(config).attach_pod(reducer)

    @staticmethod
    def _typed_stage_state(
        result: NodeExecutionResult,
        component: str,
    ) -> dict[str, Any]:
        descriptor = result.outputs.get("stage_state")
        if not isinstance(descriptor, dict):
            raise ValueError(f"{component} 缓存状态描述缺失")
        if descriptor.get("schema_version") != "1.0":
            raise ValueError(f"{component} 缓存状态版本不受支持")
        if descriptor.get("component") != component:
            raise ValueError(f"{component} 缓存状态组件不匹配")
        digest = descriptor.get("checkpoint_sha256")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
        ):
            raise ValueError(f"{component} 缓存状态摘要无效")
        return descriptor

    @staticmethod
    def _checkpoint_sha256(path: str | Path) -> str:
        import hashlib

        digest = hashlib.sha256()
        with Path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _graph_output_artifact(
        ctx: JobContext,
        node_context: NodeExecutionContext,
        port: str,
        path: str | Path | None,
        *,
        format: str,
        kind: str = "stage_output",
        version: str = "1.0",
    ) -> dict[str, Any]:
        if path is None:
            return {}
        profile = ctx.extra.get("execution_profile")
        if profile is None:
            return {}
        node = next(
            (item for item in profile.graph.nodes if item.node_id == node_context.node_id),
            None,
        )
        if node is None or port not in node.output_ports:
            return {}
        from dsnnml.domain.artifacts import ArtifactRef

        artifact = ArtifactRef.from_local_file(
            (f"{profile.graph.graph_id}:{node_context.node_id}:{port}"),
            path,
            kind=kind,
            format=format,
            version=version,
            metadata={
                "component": node_context.component,
                "node_id": node_context.node_id,
                "port": port,
            },
        )
        return {port: artifact}

    @staticmethod
    def _load_stage_output_checkpoint(
        node_context: NodeExecutionContext,
        port: str,
        *,
        expected_component: str,
        supported_versions: set[str],
        map_location: str,
    ) -> tuple[dict[str, Any], Path]:
        """Load one checksum-verified graph input with restricted Torch semantics."""
        artifact = node_context.inputs.get(port)
        if artifact is None:
            raise ValueError(f"{node_context.component} 缺少图输入端口: {port}")
        if artifact.kind != "stage_output":
            raise ValueError(f"{node_context.component}.{port} 必须引用 stage_output")
        if artifact.format.lower() != "application/x-pytorch":
            raise ValueError(f"{node_context.component}.{port} 制品格式不受支持")
        metadata_component = artifact.metadata.get("component")
        if metadata_component is not None and metadata_component != expected_component:
            raise ValueError(f"{node_context.component}.{port} 来源组件不匹配")
        path = artifact.local_path()
        if path is None or not path.is_file():
            raise ValueError(f"{node_context.component}.{port} 无法物化为本地检查点")

        import torch

        checkpoint = torch.load(
            path,
            map_location=map_location,
            weights_only=True,
        )
        if not isinstance(checkpoint, dict):
            raise ValueError(f"{node_context.component}.{port} 检查点必须是字典")
        if checkpoint.get("component") != expected_component:
            raise ValueError(f"{node_context.component}.{port} 检查点组件不匹配")
        version = checkpoint.get("schema_version")
        if version not in supported_versions:
            raise ValueError(f"{node_context.component}.{port} 检查点版本不受支持")
        metadata_node_id = artifact.metadata.get("node_id")
        checkpoint_node_id = checkpoint.get("node_id")
        if metadata_node_id is not None and checkpoint_node_id != metadata_node_id:
            raise ValueError(f"{node_context.component}.{port} 检查点节点不匹配")
        return checkpoint, path

    @staticmethod
    def _pod_from_checkpoint(
        checkpoint: dict[str, Any],
        *,
        device: str,
    ):
        from dsnnml.models.reduction import (
            PODFitReport,
            PODReducer,
            PODReducerConfig,
        )

        if checkpoint.get("schema_version") != "1.0":
            raise ValueError("PODReducer 检查点版本不受支持")
        if checkpoint.get("component") != "PODReducer":
            raise ValueError("PODReducer 检查点组件不匹配")
        config = checkpoint.get("config")
        fit_report = checkpoint.get("fit_report")
        model_state = checkpoint.get("state_dict")
        if not all(isinstance(value, dict) for value in (config, fit_report, model_state)):
            raise ValueError("PODReducer 检查点字段不完整")
        reducer = PODReducer(PODReducerConfig(**config)).to(device)
        reducer.load_state_dict(model_state)
        return reducer, PODFitReport(**fit_report)

    def _verified_restored_checkpoint(
        self,
        state: dict[str, Any],
        result: NodeExecutionResult,
        descriptor: dict[str, Any],
    ) -> dict[str, Any]:
        manifest = result.restored_manifest
        if manifest is None:
            raise ValueError("缓存命中缺少已验证阶段清单")
        integrity = manifest.get("artifact_integrity") or {}
        checkpoint_integrity = integrity.get("checkpoint") or {}
        if checkpoint_integrity.get("sha256") != descriptor["checkpoint_sha256"]:
            raise ValueError("缓存状态摘要与阶段清单不一致")
        store = state["job_context"].extra["stage_manifests"]
        checkpoint = store.load_checkpoint(manifest)
        if not isinstance(checkpoint, dict):
            raise ValueError("阶段检查点不是受支持的字典格式")
        if checkpoint.get("schema_version") != "1.0":
            raise ValueError("阶段检查点版本不受支持")
        return checkpoint

    def _restore_auxiliary_stage(
        self,
        component: str,
        state: dict[str, Any],
        result: NodeExecutionResult,
    ) -> None:
        import torch

        descriptor = self._typed_stage_state(result, component)
        checkpoint = self._verified_restored_checkpoint(
            state,
            result,
            descriptor,
        )
        ctx = state["job_context"]
        if component == "PODReducer":
            from dsnnml.models.reduction import (
                PODFitReport,
                PODReducer,
                PODReducerConfig,
            )

            config = checkpoint.get("config")
            fit_report = checkpoint.get("fit_report")
            model_state = checkpoint.get("state_dict")
            if not all(isinstance(value, dict) for value in (config, fit_report, model_state)):
                raise ValueError("PODReducer 检查点字段不完整")
            reducer = PODReducer(PODReducerConfig(**config)).to(ctx.device)
            reducer.load_state_dict(model_state)
            report = PODFitReport(**fit_report)
            gnn = self._build_auxiliary_gnn(
                state,
                reducer,
                report,
            ).to(ctx.device)
            with torch.no_grad():
                coeff_tr = reducer.encode(state["f_tr"].to(ctx.device)).detach()
                coeff_val = reducer.encode(state["f_val_d"]).detach()
            state.update(
                {
                    "gnn": gnn,
                    "reducer": reducer,
                    "report": report,
                    "coeff_tr": coeff_tr,
                    "coeff_val": coeff_val,
                    "pod_checkpoint": result.artifacts["checkpoint"],
                }
            )
            return

        if component == "GNNTopologyModel":
            from dsnnml.models.gnn_topology import (
                GNNTopologyConfig,
                GNNTopologyModel,
            )

            config = checkpoint.get("config")
            model_state = checkpoint.get("state_dict")
            history = descriptor.get("history")
            if not isinstance(config, dict) or not isinstance(model_state, dict):
                raise ValueError("GNNTopologyModel 检查点字段不完整")
            if not isinstance(history, list) or not all(isinstance(item, dict) for item in history):
                raise ValueError("GNNTopologyModel 训练历史无效")
            gnn = (
                GNNTopologyModel(GNNTopologyConfig(**config))
                .attach_pod(state["reducer"])
                .to(ctx.device)
            )
            gnn.load_state_dict(model_state)
            state.update(
                {
                    "gnn": gnn,
                    "best_epoch": int(descriptor["best_epoch"]),
                    "best_val": float(descriptor["best_val_loss"]),
                    "history": history,
                    "coeff_drop": float(descriptor["coeff_mse_reduction"]),
                    "gnn_checkpoint": result.artifacts["checkpoint"],
                }
            )
            return

        raise ValueError(f"不支持恢复的场代理组件: {component}")

    def _execute_pod_node(
        self,
        node_context: NodeExecutionContext,
    ) -> NodeExecutionResult:
        if node_context.runtime is not None and node_context.runtime.metadata.get("execution_shape") == "same_grid_temporal_v1":
            from dsnnml.service.temporal_field_execution import execute_temporal_node

            return execute_temporal_node(node_context)
        if "state" not in node_context.payload:
            return self._execute_reduction_node(node_context)
        import torch

        from dsnnml.models.reduction import PODReducer

        state = node_context.payload["state"]
        ctx = state["job_context"]
        f_tr = state["f_tr"]
        reducer, report = PODReducer.fit(
            f_tr,
            n_modes=state["pod_n_modes"],
            energy_threshold=state["pod_energy_threshold"],
            field_variables=state["field_vars"],
        )
        checkpoint_dir = ctx.job_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        pod_checkpoint = checkpoint_dir / f"{node_context.node_id}-pod.pt"
        torch.save(
            {
                "schema_version": "1.0",
                "component": node_context.component,
                "node_id": node_context.node_id,
                "config": vars(reducer.config),
                "state_dict": reducer.state_dict(),
                "fit_report": report._asdict(),
            },
            pod_checkpoint,
        )
        output_artifacts = self._graph_output_artifact(
            ctx,
            node_context,
            "coefficients",
            pod_checkpoint,
            format="application/x-pytorch",
        )
        if output_artifacts:
            # Typed graphs must prove that the next node can rebuild from the
            # published artifact instead of inheriting live model objects.
            for key in ("gnn", "reducer", "report", "coeff_tr", "coeff_val"):
                state.pop(key, None)
        else:
            gnn = self._build_auxiliary_gnn(state, reducer, report)
            gnn = gnn.to(ctx.device)
            reducer = reducer.to(ctx.device)
            with torch.no_grad():
                coeff_tr = reducer.encode(f_tr.to(ctx.device)).detach()
                coeff_val = reducer.encode(state["f_val_d"]).detach()
            state.update(
                {
                    "gnn": gnn,
                    "reducer": reducer,
                    "report": report,
                    "coeff_tr": coeff_tr,
                    "coeff_val": coeff_val,
                }
            )
        state["pod_checkpoint"] = str(pod_checkpoint)
        return NodeExecutionResult(
            metrics={
                "energy_captured": float(report.energy_captured),
                "n_modes": report.n_modes,
            },
            artifacts={"checkpoint": str(pod_checkpoint)},
            output_artifacts=output_artifacts,
            outputs={
                "stage_state": {
                    "schema_version": "1.0",
                    "component": node_context.component,
                    "execution_fingerprint": (node_context.execution_fingerprint),
                    "checkpoint_sha256": self._checkpoint_sha256(pod_checkpoint),
                    "fit_report": report._asdict(),
                }
            },
        )

    @staticmethod
    def _execute_reduction_node(
        node_context: NodeExecutionContext,
    ) -> NodeExecutionResult:
        from dsnnml.service.reduction_execution import execute_reduction

        return execute_reduction(node_context)

    @staticmethod
    def _execute_rom_node(
        node_context: NodeExecutionContext,
    ) -> NodeExecutionResult:
        from dsnnml.service.rom_execution import execute_rom

        return execute_rom(node_context)

    @staticmethod
    def _execute_rbf_node(
        node_context: NodeExecutionContext,
    ) -> NodeExecutionResult:
        from dsnnml.service.rbf_execution import execute_rbf_lifter

        return execute_rbf_lifter(node_context)

    @staticmethod
    def _execute_anomaly_node(
        node_context: NodeExecutionContext,
    ) -> NodeExecutionResult:
        from dsnnml.service.anomaly_execution import execute_transformer_anomaly

        return execute_transformer_anomaly(node_context)

    @staticmethod
    def _execute_cnn_node(
        node_context: NodeExecutionContext,
    ) -> NodeExecutionResult:
        from dsnnml.service.cnn_execution import execute_cnn_field

        return execute_cnn_field(node_context)

    def _execute_gnn_node(
        self,
        node_context: NodeExecutionContext,
    ) -> NodeExecutionResult:
        import torch

        from dsnnml.training.logger import TrainingLogger
        from dsnnml.training.metrics import compute_metrics
        from dsnnml.training.resume_checkpoint import RunCheckpointStore

        state = node_context.payload["state"]
        ctx = state["job_context"]
        epochs = state["epochs"]
        lr = state["lr"]
        patience = state["patience"]
        pod_payload: dict[str, Any] | None = None
        if "coefficients" in node_context.inputs:
            pod_payload, pod_path = self._load_stage_output_checkpoint(
                node_context,
                "coefficients",
                expected_component="PODReducer",
                supported_versions={"1.0"},
                map_location=ctx.device,
            )
            reducer, report = self._pod_from_checkpoint(
                pod_payload,
                device=ctx.device,
            )
            gnn = self._build_auxiliary_gnn(
                state,
                reducer,
                report,
            ).to(ctx.device)
            with torch.no_grad():
                coeff_tr = reducer.encode(state["f_tr"].to(ctx.device)).detach()
                coeff_val = reducer.encode(state["f_val_d"]).detach()
            pod_checkpoint = str(pod_path)
        else:
            gnn = state["gnn"]
            reducer = state["reducer"]
            report = state["report"]
            coeff_tr = state["coeff_tr"]
            coeff_val = state["coeff_val"]
            pod_checkpoint = state["pod_checkpoint"]
        r = report.n_modes
        constraint_bundle = state["constraint_bundle"]
        pinn_on = state["pinn_on"]
        c_tr_d, c_val_d = state["c_tr_d"], state["c_val_d"]
        f_val_d = state["f_val_d"]
        field_vars = state["field_vars"]
        lam_phys = constraint_bundle.weight

        def build_optimizer():
            optimizer = torch.optim.Adam(gnn.parameters(), lr=lr)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=epochs,
            )
            return optimizer, scheduler

        opt, sched = build_optimizer()
        loss_fn = torch.nn.MSELoss()
        best_val, best_epoch, best_state = float("inf"), 0, None
        history: list[dict] = []
        first_loss = None
        resumed_from_epoch = 0
        resume_status = "not_requested"
        resume_source_job_id, resume_source_root = self._resume_source(ctx)
        resume_store = RunCheckpointStore(
            ctx.job_dir / "checkpoints" / "in_progress",
            component=node_context.component,
            node_id=node_context.node_id,
            execution_fingerprint=node_context.execution_fingerprint,
            run_id=ctx.job_id,
            checkpoint_index=CheckpointIndex(ctx.job_dir.parent),
        )
        restore = resume_store.restore(
            (
                resume_source_root / "checkpoints" / "in_progress"
                if resume_source_root is not None
                else None
            ),
            source_job_id=resume_source_job_id,
        )
        resume_payload = restore.payload
        resume_status = restore.status
        resume_source_job_id = restore.source_job_id
        if resume_payload is not None:
            initial_state = {key: value.detach().clone() for key, value in gnn.state_dict().items()}
            try:
                completed_epoch = int(resume_payload["completed_epoch"])
                restored_history = resume_payload["history"]
                if (
                    completed_epoch < 1
                    or completed_epoch > epochs
                    or not isinstance(restored_history, list)
                    or len(restored_history) != completed_epoch
                ):
                    raise ValueError("invalid epoch/history")
                gnn.load_state_dict(resume_payload["model_state_dict"])
                opt.load_state_dict(resume_payload["optimizer_state_dict"])
                sched.load_state_dict(resume_payload["scheduler_state_dict"])
                history = [dict(item) for item in restored_history]
                best_val = float(resume_payload["best_val_loss"])
                best_epoch = int(resume_payload["best_epoch"])
                raw_best_state = resume_payload["best_state_dict"]
                if not isinstance(raw_best_state, dict):
                    raise ValueError("best state missing")
                best_state = raw_best_state
                raw_first_loss = resume_payload.get("first_loss")
                first_loss = float(raw_first_loss) if raw_first_loss is not None else None
                resumed_from_epoch = completed_epoch
            except (KeyError, TypeError, ValueError, RuntimeError):
                gnn.load_state_dict(initial_state)
                opt, sched = build_optimizer()
                best_val, best_epoch, best_state = float("inf"), 0, None
                history = []
                first_loss = None
                resume_status = "checkpoint_state_invalid"

        def _field_r2() -> float:
            gnn.eval()
            with torch.no_grad():
                recon = gnn.reconstruct(c_val_d)
            return compute_metrics(
                recon.reshape(-1, 1).cpu(),
                f_val_d.reshape(-1, 1).cpu(),
                ["distortion_field"],
            ).r2

        with TrainingLogger(
            ctx.events_path,
            job_id=state["job_id"],
            subject_id=state["subject_id"],
            context={
                "stage_id": node_context.stage_id,
                "node_id": node_context.node_id,
                "component": node_context.component,
            },
        ) as event_log:
            event_log.run_start(
                epochs=epochs,
                lr=lr,
                device=ctx.device,
                num_params=sum(p.numel() for p in gnn.parameters()),
                output_variables=field_vars,
                model="GNNTopologyModel" + ("+PINN" if pinn_on else ""),
                pod_modes=r,
                pod_energy=report.energy_captured,
                pinn_enabled=pinn_on,
                pinn_lambda=lam_phys,
                pinn_equations=constraint_bundle.equations if pinn_on else [],
                constraint_warnings=constraint_bundle.warnings,
                resumed_from_epoch=resumed_from_epoch,
                resume_status=resume_status,
                resume_source_job_id=(resume_source_job_id if resumed_from_epoch else ""),
            )
            epoch = resumed_from_epoch
            for epoch in range(resumed_from_epoch + 1, epochs + 1):
                self._check_cancellation(ctx, "gnn_epoch_start")
                gnn.train()
                opt.zero_grad()
                data_loss = loss_fn(gnn(c_tr_d), coeff_tr)
                if constraint_bundle.enabled:
                    phys = constraint_bundle.penalty(gnn.reconstruct(c_tr_d), c_tr_d, gnn)
                    loss = data_loss + lam_phys * phys
                else:
                    phys = None
                    loss = data_loss
                loss.backward()
                opt.step()
                sched.step()
                if first_loss is None:
                    first_loss = data_loss.item()
                gnn.eval()
                with torch.no_grad():
                    val_loss = loss_fn(gnn(c_val_d), coeff_val).item()
                rec = {
                    "epoch": epoch,
                    "train_loss": data_loss.item(),
                    "val_loss": val_loss,
                    "val_r2": _field_r2(),
                    "lr": opt.param_groups[0]["lr"],
                }
                if phys is not None:
                    rec["phys_residual"] = float(phys.item())
                history.append(rec)
                event_log.epoch(rec)
                self._check_cancellation(ctx, "gnn_epoch_end")
                if val_loss < best_val - 1e-9:
                    best_val, best_epoch = val_loss, epoch
                    best_state = {k: v.detach().clone() for k, v in gnn.state_dict().items()}
                try:
                    resume_store.save(
                        {
                            "total_epochs": epochs,
                            "model_state_dict": gnn.state_dict(),
                            "optimizer_state_dict": opt.state_dict(),
                            "scheduler_state_dict": sched.state_dict(),
                            "history": history,
                            "best_val_loss": best_val,
                            "best_epoch": best_epoch,
                            "best_state_dict": best_state,
                            "first_loss": first_loss,
                        },
                        completed_epoch=epoch,
                    )
                except (OSError, RuntimeError, ValueError):
                    pass
                if epoch - best_epoch >= patience:
                    break
            if best_state is not None:
                gnn.load_state_dict(best_state)
            event_log.run_end(
                best_epoch=best_epoch,
                best_val_loss=best_val,
                stopped_early=(epoch < epochs),
                resumed_from_epoch=resumed_from_epoch,
            )
        last_data = history[-1]["train_loss"] if history else 1.0
        coeff_drop = (first_loss / max(last_data, 1e-12)) if first_loss else 1.0
        state.update(
            {
                "best_epoch": best_epoch,
                "best_val": best_val,
                "history": history,
                "coeff_drop": coeff_drop,
                "resumed_from_epoch": resumed_from_epoch,
                "resume_status": resume_status,
                "resume_source_job_id": (resume_source_job_id if resumed_from_epoch else ""),
            }
        )
        checkpoint_dir = ctx.job_dir / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        gnn_checkpoint = checkpoint_dir / f"{node_context.node_id}-gnn.pt"
        checkpoint_payload = {
            "schema_version": "2.0" if pod_payload is not None else "1.0",
            "component": node_context.component,
            "node_id": node_context.node_id,
            "config": vars(gnn.config),
            "state_dict": gnn.state_dict(),
            "best_epoch": best_epoch,
            "best_val_loss": float(best_val),
            "history": history,
            "coeff_mse_reduction": coeff_drop,
            "resumed_from_epoch": resumed_from_epoch,
            "resume_status": resume_status,
            "resume_source_job_id": (resume_source_job_id if resumed_from_epoch else ""),
        }
        if pod_payload is not None:
            checkpoint_payload["pod"] = pod_payload
        else:
            checkpoint_payload["pod_checkpoint"] = pod_checkpoint
        torch.save(checkpoint_payload, gnn_checkpoint)
        resume_store.clear()
        state["gnn_checkpoint"] = str(gnn_checkpoint)
        output_artifacts = self._graph_output_artifact(
            ctx,
            node_context,
            "predicted_coefficients",
            gnn_checkpoint,
            format="application/x-pytorch",
            version="2.0",
        )
        if output_artifacts:
            for key in ("gnn", "reducer", "report", "coeff_tr", "coeff_val"):
                state.pop(key, None)
        return NodeExecutionResult(
            metrics={
                "best_epoch": best_epoch,
                "best_val_loss": float(best_val),
            },
            artifacts={"checkpoint": str(gnn_checkpoint)},
            output_artifacts=output_artifacts,
            outputs={
                "stage_state": {
                    "schema_version": "1.0",
                    "component": node_context.component,
                    "execution_fingerprint": (node_context.execution_fingerprint),
                    "checkpoint_sha256": self._checkpoint_sha256(gnn_checkpoint),
                    "best_epoch": best_epoch,
                    "best_val_loss": float(best_val),
                    "history": history,
                    "coeff_mse_reduction": coeff_drop,
                    "resumed_from_epoch": resumed_from_epoch,
                    "resume_status": resume_status,
                    "resume_source_job_id": (resume_source_job_id if resumed_from_epoch else ""),
                }
            },
        )

    def _execute_decoder_node(
        self,
        node_context: NodeExecutionContext,
    ) -> NodeExecutionResult:
        if node_context.runtime is not None and node_context.runtime.metadata.get("execution_shape") == "same_grid_temporal_v1":
            from dsnnml.service.temporal_field_execution import execute_temporal_node

            return execute_temporal_node(node_context)
        import torch

        from dsnnml.training.metrics import compute_metrics
        from dsnnml.training.report import ModelReportGenerator

        state = node_context.payload["state"]
        ctx = state["job_context"]
        cond_vars, field_vars = state["cond_vars"], state["field_vars"]
        n_rings, n_sectors = state["n_rings"], state["n_sectors"]
        constraint_bundle = state["constraint_bundle"]
        pinn_on = state["pinn_on"]
        lam_phys = constraint_bundle.weight
        if "coefficients" in node_context.inputs:
            checkpoint, _ = self._load_stage_output_checkpoint(
                node_context,
                "coefficients",
                expected_component="GNNTopologyModel",
                supported_versions={"2.0"},
                map_location=ctx.device,
            )
            pod_payload = checkpoint.get("pod")
            if not isinstance(pod_payload, dict):
                raise ValueError("GNNTopologyModel 检查点缺少 POD 制品")
            reducer, report = self._pod_from_checkpoint(
                pod_payload,
                device=ctx.device,
            )
            from dsnnml.models.gnn_topology import (
                GNNTopologyConfig,
                GNNTopologyModel,
            )

            config = checkpoint.get("config")
            model_state = checkpoint.get("state_dict")
            history = checkpoint.get("history")
            if not isinstance(config, dict) or not isinstance(
                model_state,
                dict,
            ):
                raise ValueError("GNNTopologyModel 检查点字段不完整")
            if not isinstance(history, list) or not all(isinstance(item, dict) for item in history):
                raise ValueError("GNNTopologyModel 训练历史无效")
            gnn = GNNTopologyModel(GNNTopologyConfig(**config)).attach_pod(reducer).to(ctx.device)
            gnn.load_state_dict(model_state)
            best_epoch = int(checkpoint["best_epoch"])
            best_val = float(checkpoint["best_val_loss"])
            coeff_drop = float(checkpoint["coeff_mse_reduction"])
            resumed_from_epoch = int(checkpoint.get("resumed_from_epoch", 0))
            resume_status = str(checkpoint.get("resume_status", "not_requested"))
            resume_source_job_id = str(checkpoint.get("resume_source_job_id", ""))
        else:
            gnn = state["gnn"]
            reducer = state["reducer"]
            report = state["report"]
            best_epoch = state["best_epoch"]
            best_val = state["best_val"]
            history = state["history"]
            coeff_drop = state["coeff_drop"]
            resumed_from_epoch = state.get("resumed_from_epoch", 0)
            resume_status = state.get("resume_status", "not_requested")
            resume_source_job_id = state.get("resume_source_job_id", "")
        r = report.n_modes
        epochs = state["epochs"]
        c_ho_d = state["c_ho"].to(ctx.device)
        f_ho_d = state["f_ho"].to(ctx.device)
        gnn.eval()
        with torch.no_grad():
            recon_ho = gnn.reconstruct(c_ho_d)
        num = torch.linalg.norm(f_ho_d - recon_ho, dim=-1)
        den = torch.linalg.norm(f_ho_d - reducer.field_mean, dim=-1).clamp(min=1e-12)
        rel_l2 = float((num / den).mean())
        metrics = compute_metrics(
            recon_ho.reshape(-1, 1).cpu(),
            f_ho_d.reshape(-1, 1).cpu(),
            ["distortion_field"],
        )
        conservation: dict[str, float] | None = None
        if pinn_on:
            with torch.no_grad():
                diagnostic_values = constraint_bundle.diagnostics(recon_ho, c_ho_d, gnn)
                conservation = {
                    "mass_residual": diagnostic_values.get("mass_conservation", 0.0),
                    "momentum_residual": diagnostic_values.get("momentum_conservation", 0.0),
                }
        decoder_metrics = {
            "r2": float(metrics.r2),
            "relative_l2": rel_l2,
        }
        decoder_stage = {
            "stage_id": node_context.stage_id,
            "node_id": node_context.node_id,
            "component": node_context.component,
            "status": "succeeded",
            "metrics": decoder_metrics,
        }
        stage_results = [result.stage_result() for result in state["node_results"]] + [
            decoder_stage
        ]
        onnx_path: str | None = None
        latency: dict[str, Any] | None = None
        fmu_report: dict[str, Any] | None = None
        if ctx.overrides.get("export_onnx", True):
            onnx_path = self._export_field_onnx(gnn, len(cond_vars), ctx)
            if onnx_path is not None:
                latency = self._onnx_latency_probe(onnx_path, len(cond_vars))
                if ctx.overrides.get("fmu_check", True):
                    fmu_report = self._surrogate_fmu_readiness(
                        onnx_path,
                        len(cond_vars),
                        state["fmu_step_ms"],
                    )
        from types import SimpleNamespace

        train_result = SimpleNamespace(
            best_epoch=best_epoch,
            best_val_loss=best_val,
            history=history,
        )
        gen = ModelReportGenerator()
        card = gen.generate(
            model=gnn,
            metrics=metrics,
            training_result=train_result,
            job_id=state["job_id"],
            subject_id=state["subject_id"],
            subject_name=state["subject_name"],
            architecture=state["architecture"],
            input_variables=cond_vars,
            output_variables=field_vars,
            hyperparams={
                "epochs": epochs,
                "lr": state["lr"],
                "n_rings": n_rings,
                "n_sectors": n_sectors,
                "hidden_dim": gnn.config.hidden_dim,
                "n_layers": gnn.config.n_layers,
            },
            physics={
                "pod_modes": r,
                "pod_energy_captured": report.energy_captured,
                "pod_compress_ratio": report.compress_ratio,
                "field_dim": report.field_dim,
                "pinn_enabled": pinn_on,
                "pinn_lambda": lam_phys,
                "pinn_equations": constraint_bundle.equations if pinn_on else [],
                "constraint_warnings": constraint_bundle.warnings,
                **({"conservation_residual": conservation} if conservation else {}),
            },
            artifacts={
                "data_source": state["data_source"],
                "event_log": str(ctx.events_path),
                "onnx_step_model": onnx_path,
            },
            extra={
                "data_loader": state["data_loader"],
                "source_artifact_id": state["source_artifact_id"],
                **({"dataset_split": state["split"]} if "split" in state else {}),
                "holdout_field_r2": metrics.r2,
                "holdout_relative_l2": rel_l2,
                "coeff_mse_reduction": coeff_drop,
                "surrogate_latency": latency,
                "fmu_readiness": fmu_report,
                "stage_results": stage_results,
                "resumed_from_epoch": resumed_from_epoch,
                "resume_status": resume_status,
                "resume_source_job_id": resume_source_job_id,
            },
        )
        gen.save(card, ctx.card_path)
        summary = {
            "track": "auxiliary_surrogate",
            "best_epoch": best_epoch,
            "best_val_loss": float(best_val),
            "r2": float(metrics.r2),
            "relative_l2": rel_l2,
            "onnx_step_model": onnx_path,
            "surrogate_p99_us": (latency or {}).get("p99_us"),
            "pinn_enabled": pinn_on,
            "pinn_equations": constraint_bundle.equations if pinn_on else [],
            "constraint_warnings": constraint_bundle.warnings,
            "stage_results": stage_results,
            "fmu_ready": bool(fmu_report and fmu_report.get("ok")),
            "fmu_p99_us": (fmu_report or {}).get("p99_us"),
            "resumed_from_epoch": resumed_from_epoch,
            "resume_status": resume_status,
            "resume_source_job_id": resume_source_job_id,
        }
        if conservation:
            summary["conservation_residual"] = conservation
        return NodeExecutionResult(
            metrics=decoder_metrics,
            artifacts={"onnx_step_model": onnx_path} if onnx_path else {},
            output_artifacts=self._graph_output_artifact(
                ctx,
                node_context,
                "reconstructed_field",
                onnx_path,
                format="onnx",
                kind="model",
            ),
            outputs={"summary": summary},
        )

    @staticmethod
    def _export_field_onnx(gnn, cond_dim: int, ctx: JobContext) -> str | None:
        """导出 cond→全场 reconstruct 的 ONNX 到 job_dir/onnx（落到 model_path）。

        best-effort：缺 onnx/torch 导出环境则返回 None，不拖垮训练任务。
        """
        try:
            import torch

            out_dir = ctx.job_dir / "onnx"
            out_dir.mkdir(parents=True, exist_ok=True)
            path = Path(ctx.model_path) if ctx.model_path else out_dir / "blackbox_step.onnx"

            class _ReconWrap(torch.nn.Module):
                def __init__(self, m):
                    super().__init__()
                    self.m = m

                def forward(self, cond):
                    return self.m.reconstruct(cond)

            wrap = _ReconWrap(gnn).to("cpu").eval()
            dummy = torch.zeros(1, cond_dim)
            torch.onnx.export(
                wrap,
                (dummy,),
                str(path),
                input_names=["cond"],
                output_names=["field"],
                dynamic_axes={"cond": {0: "batch"}, "field": {0: "batch"}},
                opset_version=18,
                dynamo=False,
            )
            if ctx.device != "cpu":
                gnn.to(ctx.device)
            return str(path)
        except Exception:  # noqa: BLE001 — 导出失败不应使任务失败
            return None

    @staticmethod
    def _onnx_latency_probe(
        onnx_path: str, cond_dim: int, runs: int = _GNN_LATENCY_RUNS
    ) -> dict[str, Any] | None:
        """onnxruntime 量 cond→全场在线延迟（p50/p99）。缺 ort 则返回 None。"""
        try:
            import time

            import numpy as np
            import onnxruntime as ort

            sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            feed = {"cond": np.zeros((1, cond_dim), dtype=np.float32)}
            for _ in range(100):
                sess.run(None, feed)
            samples = []
            for _ in range(runs):
                t0 = time.perf_counter()
                sess.run(None, feed)
                samples.append((time.perf_counter() - t0) * 1e6)
            arr = np.array(samples)
            return {
                "p50_us": float(np.percentile(arr, 50)),
                "p99_us": float(np.percentile(arr, 99)),
                "runs": runs,
            }
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _export_onnx(model, cfg, ctx: JobContext) -> str:
        """导出 FMU 实时推理用的 step 模型，返回 blackbox_step.onnx 路径。"""
        from dsnnml.export.onnx_exporter import ONNXExportConfig, ONNXExporter

        onnx_cfg = getattr(cfg.export, "onnx", None)
        simplify = bool(ctx.overrides.get("simplify", getattr(onnx_cfg, "optimize", True)))
        exporter = ONNXExporter(
            ONNXExportConfig(
                opset=int(getattr(onnx_cfg, "opset", 18)),
                simplify=simplify,
                export_training_model=False,  # 服务只交付 step 模型
                device="cpu",  # 导出统一在 CPU，避免设备相关算子
            )
        )
        report = exporter.export(model.to("cpu"), ctx.job_dir / "onnx")
        if ctx.device != "cpu":
            model.to(ctx.device)
        return report.step_model_path

    @staticmethod
    def _fmu_readiness(onnx_path: str, cfg) -> dict[str, Any]:
        """把导出的 ONNX 喂进 FMU 模拟器跑一段 do_step，量延迟、验就绪。

        best-effort：任何异常都收敛为 {ok: False, error: ...}，不让 FMU 自检
        失败拖垮整个训练任务（模型/卡片已产出，就绪性只是附加体检）。
        """
        from dsnnml.fmu.fmu_emulator import FMUEmulator, FMUEmulatorConfig
        from dsnnml.fmu.variable_spec import FMUVariable, FMUVariableSpec

        try:
            in_vars = cfg.model.primary.input_spec.variables
            out_vars = cfg.model.primary.output_spec.variables
            spec = FMUVariableSpec(
                inputs=[FMUVariable(v.name, getattr(v, "unit", "")) for v in in_vars],
                outputs=[FMUVariable(v.name, getattr(v, "unit", "")) for v in out_vars],
            )
            step_ms = float(getattr(getattr(cfg.export, "fmu", None), "step_ms", 1) or 1)
            fmu = FMUEmulator(
                FMUEmulatorConfig(
                    onnx_step_model_path=onnx_path,
                    variable_spec=spec,
                    step_size_ms=step_ms,
                    device="cpu",
                )
            )
            fmu.instantiate()
            fmu.enter_initialization_mode()
            fmu.exit_initialization_mode()
            for i in range(_FMU_PROBE_STEPS):
                if not fmu.do_step(i * step_ms / 1000.0, step_ms / 1000.0):
                    fmu.terminate()
                    return {"ok": False, "error": f"do_step 第 {i} 步失败"}
            stats = fmu.get_timing_stats()
            fmu.terminate()
            budget_us = step_ms * 1000.0
            p99 = stats.get("p99_us")
            return {
                "ok": p99 is not None and p99 < budget_us,
                "p99_us": p99,
                "budget_us": budget_us,
                "headroom_ratio": stats.get("headroom_ratio"),
                "steps": _FMU_PROBE_STEPS,
            }
        except Exception as exc:  # noqa: BLE001 — 自检失败不应使任务失败
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    @staticmethod
    def _surrogate_fmu_readiness(
        onnx_path: str,
        cond_dim: int,
        step_ms: float,
    ) -> dict[str, Any]:
        """把 reconstruct ONNX 喂进无状态代理 FMU 模拟器跑一段 do_step，量延迟、验就绪。

        与主黑匣 LSTM 的 `_fmu_readiness` 对称：辅助场代理也在 FMI 生命周期范式下
        （instantiate→[set_cond+do_step]×N→terminate）证明可被实时驱动且 p99 < 步预算。
        best-effort：任何异常收敛为 {ok: False, error: ...}，不拖垮任务。
        """
        try:
            import numpy as np

            from dsnnml.fmu.fmu_emulator import StatelessSurrogateEmulator

            fmu = StatelessSurrogateEmulator(onnx_path, step_size_ms=step_ms, device="cpu")
            fmu.instantiate()
            fmu.enter_initialization_mode()
            fmu.exit_initialization_mode()
            rng = np.random.default_rng(0)
            for i in range(_FMU_PROBE_STEPS):
                fmu.set_cond(rng.standard_normal(cond_dim).astype("float32"))
                if not fmu.do_step(i * step_ms / 1000.0, step_ms / 1000.0):
                    fmu.terminate()
                    return {"ok": False, "error": f"do_step 第 {i} 步失败"}
            stats = fmu.get_timing_stats()
            fmu.terminate()
            budget_us = step_ms * 1000.0
            p99 = stats.get("p99_us")
            return {
                "ok": p99 is not None and p99 < budget_us,
                "p99_us": p99,
                "budget_us": budget_us,
                "headroom_ratio": stats.get("headroom_ratio"),
                "steps": _FMU_PROBE_STEPS,
            }
        except Exception as exc:  # noqa: BLE001 — 自检失败不应使任务失败
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
