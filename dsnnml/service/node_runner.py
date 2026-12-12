"""Graph-node execution boundary used by the production runner.

The registry deliberately knows nothing about Torch or a concrete model.  It
adds stable node/stage identity, typed outputs, and consistent error context
around component-specific implementations.
"""

from __future__ import annotations

import json
import re
import typing as _typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import unquote, urlparse

from dsnnml._paths import io_path, plain_path
from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlan, ModelGraph


@dataclass(frozen=True)
class NodeExecutionEnvelope:
    """Transport-safe description of one graph-node execution.

    Training-only live objects may remain in a local payload on inline paths.
    Everything required to identify, route, fingerprint, and validate the
    node boundary is carried by this versioned JSON contract.
    """

    graph_id: str
    component: str
    node_id: str
    stage_id: str
    input_ports: _typing.Tuple[str, ...] = ()
    output_ports: _typing.Tuple[str, ...] = ()
    inputs: _typing.Dict[str, ArtifactRef] = field(default_factory=dict)
    parameters: _typing.Dict[str, Any] = field(default_factory=dict)
    execution_fingerprint: str = ""
    schema_version: str = "1.0"

    @classmethod
    def from_profile(
        cls,
        profile: GraphExecutionProfile,
        component: str,
        *,
        inputs: _typing.Union[_typing.Dict[str, ArtifactRef], None] = None,
        execution_fingerprint: str = "",
    ) -> NodeExecutionEnvelope:
        node_id = profile.node_id(component)
        if node_id is None:
            raise ValueError(f"component is not present in execution plan: {component}")
        return cls.from_plan(
            profile.graph,
            profile.plan,
            node_id,
            inputs=inputs,
            execution_fingerprint=execution_fingerprint,
        )

    @classmethod
    def from_plan(
        cls,
        graph: ModelGraph,
        plan: ExecutionPlan,
        node_id: str,
        *,
        inputs: _typing.Union[_typing.Dict[str, ArtifactRef], None] = None,
        execution_fingerprint: str = "",
    ) -> NodeExecutionEnvelope:
        """Build an envelope for any planned node, before production routing."""
        graph.validate()
        if plan.graph_id != graph.graph_id:
            raise ValueError("execution plan does not belong to model graph")
        node = next((item for item in graph.nodes if item.node_id == node_id), None)
        if node is None:
            raise ValueError(f"node is not present in model graph: {node_id}")
        stage_id = next(
            (stage.stage_id for stage in plan.stages if node_id in stage.node_ids),
            None,
        )
        if stage_id is None:
            raise ValueError(f"node is not present in execution plan: {node_id}")
        envelope = cls(
            graph_id=graph.graph_id,
            component=node.component,
            node_id=node_id,
            stage_id=stage_id,
            input_ports=tuple(node.input_ports),
            output_ports=tuple(node.output_ports),
            inputs=dict(inputs or {}),
            parameters=dict(node.parameters),
            execution_fingerprint=execution_fingerprint,
        )
        envelope.validate()
        return envelope

    @classmethod
    def from_dict(cls, raw: _typing.Dict[str, Any]) -> NodeExecutionEnvelope:
        if not isinstance(raw, dict):
            raise TypeError("node execution envelope must be an object")
        raw_inputs = raw.get("inputs") or {}
        if not isinstance(raw_inputs, dict):
            raise TypeError("node execution envelope inputs must be an object")
        raw_input_ports = raw.get("input_ports") or []
        raw_output_ports = raw.get("output_ports") or []
        raw_parameters = raw.get("parameters") or {}
        if not isinstance(raw_input_ports, (list, tuple)):
            raise TypeError("node execution envelope input_ports must be an array")
        if not isinstance(raw_output_ports, (list, tuple)):
            raise TypeError("node execution envelope output_ports must be an array")
        if not isinstance(raw_parameters, dict):
            raise TypeError("node execution envelope parameters must be an object")
        envelope = cls(
            schema_version=str(raw.get("schema_version") or ""),
            graph_id=str(raw.get("graph_id") or ""),
            component=str(raw.get("component") or ""),
            node_id=str(raw.get("node_id") or ""),
            stage_id=str(raw.get("stage_id") or ""),
            input_ports=tuple(raw_input_ports),
            output_ports=tuple(raw_output_ports),
            inputs={str(port): ArtifactRef.from_value(value) for port, value in raw_inputs.items()},
            parameters=dict(raw_parameters),
            execution_fingerprint=str(raw.get("execution_fingerprint") or ""),
        )
        envelope.validate()
        return envelope

    def validate(self) -> None:
        if self.schema_version != "1.0":
            raise ValueError(f"unsupported node execution envelope schema: {self.schema_version}")
        for name, value in {
            "graph_id": self.graph_id,
            "component": self.component,
            "node_id": self.node_id,
            "stage_id": self.stage_id,
        }.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"node execution envelope {name} is required")
        for name, ports in {
            "input_ports": self.input_ports,
            "output_ports": self.output_ports,
        }.items():
            if not all(isinstance(port, str) and port.strip() for port in ports):
                raise ValueError(f"node execution envelope {name} must contain names")
            if len(set(ports)) != len(ports):
                raise ValueError(f"node execution envelope {name} contains duplicates")
        if not all(isinstance(value, ArtifactRef) for value in self.inputs.values()):
            raise TypeError("node execution envelope inputs must contain ArtifactRef values")
        if not all(isinstance(port, str) and port.strip() for port in self.inputs):
            raise ValueError("node execution envelope input names must be non-empty strings")
        for artifact in self.inputs.values():
            artifact.validate()
        if set(self.inputs) != set(self.input_ports):
            missing = sorted(set(self.input_ports) - set(self.inputs))
            unknown = sorted(set(self.inputs) - set(self.input_ports))
            details = []
            if missing:
                details.append("missing=" + ",".join(missing))
            if unknown:
                details.append("unknown=" + ",".join(unknown))
            raise ValueError(
                "node execution envelope inputs do not match declared ports: " + "; ".join(details)
            )
        if not isinstance(self.parameters, dict):
            raise TypeError("node execution envelope parameters must be an object")
        try:
            json.dumps(
                self.to_dict(validate=False),
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("node execution envelope must be JSON serializable") from exc

    def to_dict(self, *, validate: bool = True) -> _typing.Dict[str, Any]:
        if validate:
            self.validate()
        return {
            "schema_version": self.schema_version,
            "graph_id": self.graph_id,
            "component": self.component,
            "node_id": self.node_id,
            "stage_id": self.stage_id,
            "input_ports": list(self.input_ports),
            "output_ports": list(self.output_ports),
            "inputs": {port: artifact.to_dict() for port, artifact in sorted(self.inputs.items())},
            "parameters": dict(self.parameters),
            "execution_fingerprint": self.execution_fingerprint,
        }


@dataclass(frozen=True)
class NodeRuntimeResources:
    """Transport-safe resources assigned to one node worker."""

    run_id: str
    workspace_uri: str
    device: str = "cpu"
    metadata: _typing.Dict[str, Any] = field(default_factory=dict)
    schema_version: str = "1.0"

    @classmethod
    def from_local_workspace(
        cls,
        run_id: str,
        workspace: _typing.Union[str, Path],
        *,
        device: str = "cpu",
        metadata: _typing.Union[_typing.Dict[str, Any], None] = None,
    ) -> NodeRuntimeResources:
        # Windows extended paths are an I/O detail, not a transport identity.
        path = plain_path(Path(workspace).resolve())
        if not io_path(path).is_dir():
            raise ValueError(f"node worker workspace does not exist: {path}")
        resources = cls(
            run_id=run_id,
            workspace_uri=path.as_uri(),
            device=device,
            metadata=dict(metadata or {}),
        )
        resources.validate()
        return resources

    @classmethod
    def from_dict(cls, raw: _typing.Dict[str, Any]) -> NodeRuntimeResources:
        if not isinstance(raw, dict):
            raise TypeError("node runtime resources must be an object")
        metadata = raw.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise TypeError("node runtime resources metadata must be an object")
        resources = cls(
            schema_version=str(raw.get("schema_version") or ""),
            run_id=str(raw.get("run_id") or ""),
            workspace_uri=str(raw.get("workspace_uri") or ""),
            device=str(raw.get("device") or ""),
            metadata=dict(metadata),
        )
        resources.validate()
        return resources

    def validate(self) -> None:
        if self.schema_version != "1.0":
            raise ValueError(f"unsupported node runtime resources schema: {self.schema_version}")
        for name, value in {
            "run_id": self.run_id,
            "workspace_uri": self.workspace_uri,
            "device": self.device,
        }.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"node runtime resources {name} is required")
        if not isinstance(self.metadata, dict):
            raise TypeError("node runtime resources metadata must be an object")
        if "overrides" in self.metadata:
            raise ValueError("runtime overrides are unsupported; use recipe parameters")
        try:
            json.dumps(
                self.to_dict(validate=False),
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("node runtime resources must be JSON serializable") from exc

    def to_dict(self, *, validate: bool = True) -> _typing.Dict[str, Any]:
        if validate:
            self.validate()
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "workspace_uri": self.workspace_uri,
            "device": self.device,
            "metadata": dict(self.metadata),
        }

    def local_workspace(self) -> Path:
        """Resolve an already-materialized local workspace without downloading."""
        if len(self.workspace_uri) >= 3 and self.workspace_uri[1:3] in {":/", ":\\"}:
            raw_path = self.workspace_uri
        else:
            parsed = urlparse(self.workspace_uri)
            if parsed.scheme not in ("", "file"):
                raise ValueError("node worker workspace must be local or a file URI")
            raw_path = unquote(parsed.path) if parsed.scheme == "file" else self.workspace_uri
            if parsed.scheme == "file" and parsed.netloc:
                raw_path = f"//{parsed.netloc}{raw_path}"
            if len(raw_path) >= 3 and raw_path[0] == "/" and raw_path[2] == ":":
                raw_path = raw_path[1:]
        path = Path(raw_path)
        if not path.is_absolute() or not io_path(path).is_dir():
            raise ValueError(f"node worker workspace is not materialized: {path}")
        return path.resolve()

    def workspace_path(self, relative_path: str) -> Path:
        """Resolve one workspace-owned relative path without allowing escape."""
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise ValueError("node worker relative path is required")
        candidate_path = Path(relative_path)
        if candidate_path.is_absolute():
            raise ValueError("node worker path must be relative to its workspace")
        workspace = self.local_workspace()
        candidate = (workspace / candidate_path).resolve()
        if candidate != workspace and workspace not in candidate.parents:
            raise ValueError("node worker path escapes its workspace")
        return candidate

    def sibling_workspace(self, run_id: str) -> Path:
        """Resolve one validated sibling Run without accepting an arbitrary path."""
        if not isinstance(run_id, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}",
            run_id,
        ):
            raise ValueError("node worker sibling run_id is invalid")
        workspace = self.local_workspace()
        candidate = plain_path(io_path(workspace.parent / run_id).resolve(strict=True))
        if (
            not io_path(candidate).is_dir()
            or candidate.parent != workspace.parent
            or candidate.name != run_id
            or candidate == workspace
        ):
            raise ValueError("node worker sibling workspace is invalid")
        return candidate


@dataclass(frozen=True)
class NodeExecutionRequest:
    """Versioned JSON request consumed by an independent node worker."""

    request_id: str
    envelope: NodeExecutionEnvelope
    runtime: NodeRuntimeResources
    schema_version: str = "1.0"

    @classmethod
    def from_dict(cls, raw: _typing.Dict[str, Any]) -> NodeExecutionRequest:
        if not isinstance(raw, dict):
            raise TypeError("node execution request must be an object")
        request = cls(
            schema_version=str(raw.get("schema_version") or ""),
            request_id=str(raw.get("request_id") or ""),
            envelope=NodeExecutionEnvelope.from_dict(raw.get("envelope")),
            runtime=NodeRuntimeResources.from_dict(raw.get("runtime")),
        )
        request.validate()
        return request

    @classmethod
    def from_json(cls, raw: str) -> NodeExecutionRequest:
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("node execution request must be valid JSON") from exc
        return cls.from_dict(value)

    def validate(self) -> None:
        if self.schema_version != "1.0":
            raise ValueError(f"unsupported node execution request schema: {self.schema_version}")
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("node execution request request_id is required")
        self.envelope.validate()
        self.runtime.validate()

    def to_dict(self) -> _typing.Dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "request_id": self.request_id,
            "envelope": self.envelope.to_dict(),
            "runtime": self.runtime.to_dict(),
        }

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )


@dataclass
class NodeExecutionContext:
    component: str
    node_id: str
    stage_id: str
    inputs: _typing.Dict[str, ArtifactRef] = field(default_factory=dict)
    execution_fingerprint: str = ""
    payload: _typing.Dict[str, Any] = field(default_factory=dict)
    envelope: _typing.Union[NodeExecutionEnvelope, None] = field(default=None, repr=False)
    runtime: _typing.Union[NodeRuntimeResources, None] = None
    cancellation_token: Any = field(default=None, repr=False)
    request_id: str = ""
    # Trusted local callback only; never part of envelope/runtime JSON.
    remaining_budget: Any = field(default=None, repr=False)

    @property
    def parameters(self) -> _typing.Dict[str, Any]:
        """Return graph-owned parameters, with a legacy local fallback."""
        if self.envelope is not None:
            return dict(self.envelope.parameters)
        return dict(self.payload.get("parameters") or {})


@dataclass
class NodeExecutionResult:
    metrics: _typing.Dict[str, Any] = field(default_factory=dict)
    artifacts: _typing.Dict[str, Any] = field(default_factory=dict)
    output_artifacts: _typing.Dict[str, ArtifactRef] = field(default_factory=dict)
    outputs: _typing.Dict[str, Any] = field(default_factory=dict)
    cache_hit: bool = field(default=False, init=False)
    restored_manifest: _typing.Union[_typing.Dict[str, Any], None] = field(
        default=None,
        init=False,
        repr=False,
    )

    def stage_result(self) -> _typing.Dict[str, Any]:
        result = {
            "stage_id": self.stage_id,
            "node_id": self.node_id,
            "component": self.component,
            "status": "succeeded",
            "metrics": dict(self.metrics),
        }
        if self.artifacts:
            result["artifacts"] = dict(self.artifacts)
        if self.output_artifacts:
            result["output_artifacts"] = {
                port: artifact.to_dict() for port, artifact in sorted(self.output_artifacts.items())
            }
        if self.cache_hit:
            result["cache_hit"] = True
        return result

    # Identity is attached by the registry after a runner returns. Keeping it
    # out of runner constructors prevents component implementations from
    # inventing graph ids.
    component: str = field(default="", init=False)
    node_id: str = field(default="", init=False)
    stage_id: str = field(default="", init=False)

    def to_transport_dict(self) -> _typing.Dict[str, Any]:
        """Return a strict JSON result for a process or remote boundary."""
        value = {
            "component": self.component,
            "node_id": self.node_id,
            "stage_id": self.stage_id,
            "metrics": dict(self.metrics),
            "artifacts": dict(self.artifacts),
            "output_artifacts": {
                port: artifact.to_dict() for port, artifact in sorted(self.output_artifacts.items())
            },
            "outputs": dict(self.outputs),
        }
        try:
            json.dumps(
                value,
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("node execution result must be JSON serializable") from exc
        return value

    @classmethod
    def from_transport_dict(cls, raw: _typing.Dict[str, Any]) -> NodeExecutionResult:
        if not isinstance(raw, dict):
            raise TypeError("node execution result must be an object")
        result = cls(
            metrics=dict(raw.get("metrics") or {}),
            artifacts=dict(raw.get("artifacts") or {}),
            output_artifacts={
                str(port): ArtifactRef.from_value(value)
                for port, value in dict(raw.get("output_artifacts") or {}).items()
            },
            outputs=dict(raw.get("outputs") or {}),
        )
        result.component = str(raw.get("component") or "")
        result.node_id = str(raw.get("node_id") or "")
        result.stage_id = str(raw.get("stage_id") or "")
        return result


class NodeRunner(Protocol):
    component: str

    def run(self, context: NodeExecutionContext) -> NodeExecutionResult: ...


class NodeExecutionObserver(Protocol):
    def restore(
        self,
        context: NodeExecutionContext,
    ) -> _typing.Union[NodeExecutionResult, None]: ...

    def reused(
        self,
        context: NodeExecutionContext,
        result: NodeExecutionResult,
    ) -> None: ...

    def started(self, context: NodeExecutionContext) -> None: ...

    def succeeded(
        self,
        context: NodeExecutionContext,
        result: NodeExecutionResult,
    ) -> None: ...

    def failed(
        self,
        context: NodeExecutionContext,
        error: Exception,
    ) -> None: ...


@dataclass
class FunctionNodeRunner:
    component: str
    handler: _typing.Callable[[NodeExecutionContext], NodeExecutionResult]

    def run(self, context: NodeExecutionContext) -> NodeExecutionResult:
        return self.handler(context)


class NodeExecutionError(RuntimeError):
    """A component failure enriched with graph node and stage identity."""

    def __init__(self, context: NodeExecutionContext, cause: Exception):
        self.component = context.component
        self.node_id = context.node_id
        self.stage_id = context.stage_id
        self.cause = cause
        super().__init__(
            f"node execution failed "
            f"[stage={context.stage_id}, node={context.node_id}, "
            f"component={context.component}]: {type(cause).__name__}: {cause}"
        )


class NodeRunnerRegistry:
    def __init__(self) -> None:
        self._runners: _typing.Dict[str, NodeRunner] = {}

    def register(self, runner: NodeRunner) -> None:
        if runner.component in self._runners:
            raise ValueError(f"node runner already registered: {runner.component}")
        self._runners[runner.component] = runner

    def components(self) -> _typing.Tuple[str, ...]:
        return tuple(sorted(self._runners))

    def execute(
        self,
        profile: GraphExecutionProfile,
        component: str,
        *,
        inputs: _typing.Union[_typing.Dict[str, ArtifactRef], None] = None,
        execution_fingerprint: str = "",
        observer: _typing.Union[NodeExecutionObserver, None] = None,
        payload: _typing.Union[_typing.Dict[str, Any], None] = None,
    ) -> NodeExecutionResult:
        envelope = NodeExecutionEnvelope.from_profile(
            profile,
            component,
            inputs=inputs,
            execution_fingerprint=execution_fingerprint,
        )
        return self.execute_envelope(
            envelope,
            observer=observer,
            payload=payload,
        )

    def execute_envelope(
        self,
        envelope: NodeExecutionEnvelope,
        *,
        observer: _typing.Union[NodeExecutionObserver, None] = None,
        payload: _typing.Union[_typing.Dict[str, Any], None] = None,
        runtime: _typing.Union[NodeRuntimeResources, None] = None,
        cancellation_token: Any = None,
        request_id: str = "",
        remaining_budget: Any = None,
    ) -> NodeExecutionResult:
        """Execute a node without requiring the complete model graph locally."""
        envelope.validate()
        if runtime is not None:
            runtime.validate()
        component = envelope.component
        runner = self._runners.get(component)
        if runner is None:
            raise ValueError(f"node runner is not registered: {component}")
        context = NodeExecutionContext(
            component=component,
            node_id=envelope.node_id,
            stage_id=envelope.stage_id,
            inputs=dict(envelope.inputs),
            execution_fingerprint=envelope.execution_fingerprint,
            payload=dict(payload or {}),
            envelope=envelope,
            runtime=runtime,
            cancellation_token=cancellation_token,
            request_id=request_id,
            remaining_budget=remaining_budget,
        )
        try:
            if observer is not None:
                restored = observer.restore(context)
                if restored is not None:
                    restored.component = component
                    restored.node_id = envelope.node_id
                    restored.stage_id = envelope.stage_id
                    restored.cache_hit = True
                    observer.reused(context, restored)
                    return restored
            if observer is not None:
                observer.started(context)
            result = runner.run(context)
            unknown_outputs = sorted(set(result.output_artifacts) - set(envelope.output_ports))
            if unknown_outputs:
                raise ValueError(
                    "node runner published undeclared output ports: "
                    + ", ".join(f"{envelope.node_id}.{port}" for port in unknown_outputs)
                )
            if not all(
                isinstance(artifact, ArtifactRef) for artifact in result.output_artifacts.values()
            ):
                raise TypeError("node runner output_artifacts must contain ArtifactRef values")
            result.component = component
            result.node_id = envelope.node_id
            result.stage_id = envelope.stage_id
            if observer is not None:
                observer.succeeded(context, result)
            return result
        except Exception as exc:
            if observer is not None:
                observer.failed(context, exc)
            if isinstance(exc, CancellationRequested):
                raise
            if isinstance(exc, NodeExecutionError):
                raise
            raise NodeExecutionError(context, exc) from exc

    def execute_request(
        self,
        request: NodeExecutionRequest,
        *,
        observer: _typing.Union[NodeExecutionObserver, None] = None,
        payload: _typing.Union[_typing.Dict[str, Any], None] = None,
        cancellation_token: Any = None,
        remaining_budget: Any = None,
    ) -> NodeExecutionResult:
        """Execute the same request contract used by an independent worker."""
        request.validate()
        return self.execute_envelope(
            request.envelope,
            observer=observer,
            payload=payload,
            runtime=request.runtime,
            cancellation_token=cancellation_token,
            request_id=request.request_id,
            remaining_budget=remaining_budget,
        )
