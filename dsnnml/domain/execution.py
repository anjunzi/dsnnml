"""Production execution profiles compiled from a validated model graph."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from dsnnml.domain.model_graph import (
    ComponentKind,
    ExecutionPlan,
    ModelGraph,
    TrainingMode,
)


class ExecutionShape(str, Enum):
    BLACKBOX = "blackbox"
    FIELD_SURROGATE = "field_surrogate"
    REDUCTION = "reduction"
    RECONSTRUCTION = "reconstruction"
    ANOMALY_DETECTION = "anomaly_detection"
    GRID_REGRESSION = "grid_regression"
    TEMPORAL_FIELD = "same_grid_temporal_v1"
    JOINT_TEMPORAL = "joint_temporal_v1"
    SAC_SIMULATION = "sac_simulation_v1"


class ProductionReadinessError(ValueError):
    pass


@dataclass(frozen=True)
class GraphExecutionProfile:
    shape: ExecutionShape
    graph: ModelGraph
    plan: ExecutionPlan

    @classmethod
    def compile(
        cls,
        graph: ModelGraph,
        plan: ExecutionPlan,
    ) -> GraphExecutionProfile:
        graph.validate()
        components = {
            node.component
            for node in graph.nodes
            if node.kind not in (ComponentKind.PHYSICS_CONSTRAINT, ComponentKind.OUTPUT)
        }
        component_counts: dict[str, int] = {}
        for node in graph.nodes:
            if node.kind in (
                ComponentKind.PHYSICS_CONSTRAINT,
                ComponentKind.OUTPUT,
            ):
                continue
            component_counts[node.component] = component_counts.get(node.component, 0) + 1
        duplicates = sorted(component for component, count in component_counts.items() if count > 1)
        if duplicates:
            raise ProductionReadinessError(
                "repeated production components require a per-node execution "
                "adapter: " + ", ".join(duplicates)
            )
        has_blackbox = "LSTMBlackbox" in components
        has_temporal_field = components == {"FieldSurrogate"}
        standalone_reducers = {
            "PODReducer",
            "DMDReducer",
            "KrylovReducer",
            "BalancedTruncationReducer",
        }
        reduction_components = components & standalone_reducers
        has_standalone_rbf = components == {"RBFLifter"}
        has_anomaly_detector = components == {"TransformerAnomalyDetector"}
        has_cnn_regressor = any(node.component == "CNNFieldEncoder" for node in graph.nodes)
        has_field = {
            "PODReducer",
            "GNNTopologyModel",
            "PODDecoder",
        }.issubset(components)
        node_by_component = {
            node.component: node.node_id
            for node in graph.nodes
            if node.kind is not ComponentKind.PHYSICS_CONSTRAINT
        }
        edge_pairs = {(edge.source_node, edge.target_node) for edge in graph.edges}
        if has_field:
            required_edges = {
                (
                    node_by_component["PODReducer"],
                    node_by_component["GNNTopologyModel"],
                ),
                (
                    node_by_component["GNNTopologyModel"],
                    node_by_component["PODDecoder"],
                ),
            }
            if not required_edges.issubset(edge_pairs):
                raise ProductionReadinessError(
                    "field surrogate must connect PODReducer -> GNNTopologyModel -> PODDecoder"
                )
        allowed = {
            "LSTMBlackbox",
            "PODReducer",
            "DMDReducer",
            "KrylovReducer",
            "BalancedTruncationReducer",
            "GNNTopologyModel",
            "PODDecoder",
            "FieldSurrogate",
            "RBFLifter",
            "TransformerAnomalyDetector",
            "CNNFieldEncoder",
            "JointTemporalField",
            "SACAgent",
        }
        unsupported = sorted(components - allowed)
        if unsupported:
            raise ProductionReadinessError(
                "components are not wired into production: " + ", ".join(unsupported)
            )

        if components == {"SACAgent"}:
            from dsnnml.domain.sac_contract import sac_parameters

            node = graph.nodes[0]
            if (
                len(graph.nodes) != 1
                or graph.training_mode is not TrainingMode.STAGED
                or node.kind is not ComponentKind.NEURAL_NETWORK
                or not node.trainable
                or node.input_ports != ("environment",)
                or node.output_ports != ("policy",)
            ):
                raise ProductionReadinessError(
                    "SACAgent requires one staged environment -> policy node"
                )
            try:
                sac_parameters(node.parameters)
            except ValueError as exc:
                raise ProductionReadinessError(str(exc)) from exc
            shape = ExecutionShape.SAC_SIMULATION
        elif components == {"JointTemporalField"}:
            from dsnnml.domain.joint_temporal import validate_joint_parameters

            node = graph.nodes[0]
            if (
                len(graph.nodes) != 1
                or graph.training_mode is not TrainingMode.JOINT
                or node.kind is not ComponentKind.NEURAL_NETWORK
                or not node.trainable
                or node.input_ports != ("training_data",)
                or node.output_ports != ("predictions",)
            ):
                raise ProductionReadinessError(
                    "JointTemporalField requires one joint trainable node with training_data -> predictions"
                )
            try:
                validate_joint_parameters(node.parameters)
            except ValueError as exc:
                raise ProductionReadinessError(str(exc)) from exc
            shape = ExecutionShape.JOINT_TEMPORAL
        elif components == {"PODReducer", "LSTMBlackbox", "PODDecoder"}:
            from dsnnml.domain.temporal_graph import validate_temporal_graph

            try:
                if any("incremental" in node.parameters for node in graph.nodes):
                    from dsnnml.domain.temporal_incremental import (
                        resolved_temporal_candidate_parameters,
                    )

                    resolved_temporal_candidate_parameters(graph)
                else:
                    validate_temporal_graph(graph)
            except ValueError as exc:
                raise ProductionReadinessError(str(exc)) from exc
            shape = ExecutionShape.TEMPORAL_FIELD
        elif has_cnn_regressor:
            node = next(node for node in graph.nodes if node.component == "CNNFieldEncoder")
            if (
                len(graph.nodes) != 1
                or node.kind is not ComponentKind.NEURAL_NETWORK
                or not node.trainable
                or node.input_ports != ("training_data",)
                or node.output_ports != ("predictions",)
            ):
                raise ProductionReadinessError(
                    "CNNFieldEncoder must be one trainable neural_network node "
                    "with input_ports=[training_data] and output_ports=[predictions]"
                )
            if graph.training_mode is not TrainingMode.STAGED:
                raise ProductionReadinessError("CNNFieldEncoder requires training_mode=staged")
            for name in ("input_variables", "output_variables"):
                values = node.parameters.get(name)
                if (
                    not isinstance(values, list)
                    or not values
                    or not all(isinstance(value, str) and value.strip() for value in values)
                    or len({value.strip() for value in values}) != len(values)
                ):
                    raise ProductionReadinessError(
                        f"CNNFieldEncoder parameters.{name} must be unique non-empty variable names"
                    )
            for name in ("grid_height", "grid_width"):
                value = node.parameters.get(name)
                if isinstance(value, bool) or not isinstance(value, int) or value < 2:
                    raise ProductionReadinessError(
                        f"CNNFieldEncoder parameters.{name} must be an integer >= 2"
                    )
            shape = ExecutionShape.GRID_REGRESSION
            interval = node.parameters.get("checkpoint_interval_batches", 0)
            if type(interval) is not int or interval < 0:
                raise ProductionReadinessError(
                    "CNNFieldEncoder parameters.checkpoint_interval_batches must be a nonnegative integer"
                )
            if "hpo" in node.parameters:
                if "incremental" in node.parameters:
                    raise ProductionReadinessError(
                        "HPO and incremental training cannot be combined in this version"
                    )
                from dsnnml.domain.cnn_search import plan_cnn_search

                try:
                    plan_cnn_search(node.parameters)
                except ValueError as exc:
                    raise ProductionReadinessError(str(exc)) from exc
            if "incremental" in node.parameters:
                from dsnnml.domain.incremental import validate_incremental

                try:
                    validate_incremental(node.parameters["incremental"], node.parameters)
                except ValueError as exc:
                    raise ProductionReadinessError(str(exc)) from exc
        elif has_anomaly_detector:
            node = next(
                node for node in graph.nodes if node.component == "TransformerAnomalyDetector"
            )
            if (
                len(graph.nodes) != 1
                or node.kind is not ComponentKind.NEURAL_NETWORK
                or not node.trainable
                or node.input_ports != ("training_data",)
                or node.output_ports != ("anomaly_scores",)
            ):
                raise ProductionReadinessError(
                    "TransformerAnomalyDetector must be one trainable neural_network "
                    "node with input_ports=[training_data] and output_ports=[anomaly_scores]"
                )
            shape = ExecutionShape.ANOMALY_DETECTION
        elif has_temporal_field:
            node = next(node for node in graph.nodes if node.component == "FieldSurrogate")
            if (
                len(graph.nodes) != 1
                or node.kind is not ComponentKind.NEURAL_NETWORK
                or not node.trainable
                or node.input_ports != ("training_data",)
            ):
                raise ProductionReadinessError(
                    "FieldSurrogate must be one trainable neural_network node "
                    "with input_ports=[training_data]"
                )
            shape = ExecutionShape.FIELD_SURROGATE
        elif has_blackbox and has_field:
            raise ProductionReadinessError(
                "legacy multi-model packages are unsupported; submit one complete model graph per order"
            )
        elif has_field:
            shape = ExecutionShape.FIELD_SURROGATE
        elif has_blackbox and components == {"LSTMBlackbox"}:
            shape = ExecutionShape.BLACKBOX
        elif (
            len(reduction_components) == 1
            and components == reduction_components
            and len(graph.nodes) == 1
        ):
            node = graph.nodes[0]
            if node.kind is not ComponentKind.REDUCTION:
                raise ProductionReadinessError("standalone reducer node must use kind=reduction")
            required_port = (
                "snapshots" if node.component in {"PODReducer", "DMDReducer"} else "lti_system"
            )
            if node.input_ports != (required_port,):
                raise ProductionReadinessError(
                    f"standalone {node.component} node must declare input_ports=[{required_port}]"
                )
            shape = ExecutionShape.REDUCTION
        elif has_standalone_rbf and len(graph.nodes) == 1:
            node = graph.nodes[0]
            if node.kind is not ComponentKind.RECONSTRUCTION:
                raise ProductionReadinessError(
                    "standalone RBFLifter node must use kind=reconstruction"
                )
            if node.input_ports != ("interpolation_data",):
                raise ProductionReadinessError(
                    "standalone RBFLifter node must declare input_ports=[interpolation_data]"
                )
            if node.output_ports != ("dense_field",):
                raise ProductionReadinessError(
                    "standalone RBFLifter node must declare output_ports=[dense_field]"
                )
            shape = ExecutionShape.RECONSTRUCTION
        else:
            raise ProductionReadinessError(
                "unsupported production graph shape; currently supported shapes are "
                "LSTMBlackbox, FieldSurrogate, standalone POD/DMD/Krylov/BT "
                "reducers, standalone RBFLifter, standalone TransformerAnomalyDetector, "
                "standalone CNNFieldEncoder, and "
                "PODReducer -> GNNTopologyModel -> PODDecoder"
            )
        profile = cls(shape=shape, graph=graph, plan=plan)
        if shape is ExecutionShape.BLACKBOX and not profile.graph_native_blackbox:
            raise ProductionReadinessError("LSTM requires a complete graph-native recipe")
        for node in graph.nodes:
            if shape is ExecutionShape.TEMPORAL_FIELD and node.component == "LSTMBlackbox" and "incremental" in node.parameters:
                continue  # Exact temporal recipe/spec was validated above, not the independent LSTM contract.
            if node.component == "GNNTopologyModel" and "incremental" not in node.parameters:
                if any(key in node.parameters for key in ("batch_size", "seed")):
                    raise ProductionReadinessError("GNN batch_size and seed are candidate-only parameters")
            if node.component == "GNNTopologyModel" and "incremental" in node.parameters:
                from dsnnml.domain.gnn_incremental import field_candidate_nodes
                from dsnnml.domain.incremental import validate_incremental

                try:
                    field_candidate_nodes(graph)
                    parameters = {"n_rings": 8, "n_sectors": 24,
                                  "n_vars": len(node.parameters.get("field_variables", [])), **node.parameters}
                    validate_incremental(node.parameters["incremental"], parameters, node.component)
                except ValueError as exc:
                    raise ProductionReadinessError(str(exc)) from exc
                continue
            if "incremental" not in node.parameters or node.component == "CNNFieldEncoder":
                continue
            supported = (
                (node.component == "LSTMBlackbox" and shape is ExecutionShape.BLACKBOX and node.output_ports == ("predictions",))
                or (node.component == "TransformerAnomalyDetector" and shape is ExecutionShape.ANOMALY_DETECTION)
            )
            if (not supported or len(graph.nodes) != 1 or graph.training_mode is not TrainingMode.STAGED
                    or node.kind is not ComponentKind.NEURAL_NETWORK or not node.trainable
                    or "hpo" in node.parameters):
                raise ProductionReadinessError("incremental requires an independent supported CNN, non-PINN LSTM or Transformer")
            from dsnnml.domain.incremental import validate_incremental

            try:
                validate_incremental(node.parameters["incremental"], node.parameters, node.component)
            except ValueError as exc:
                raise ProductionReadinessError(str(exc)) from exc
        if (
            shape is ExecutionShape.FIELD_SURROGATE
            and profile.node_id("FieldSurrogate") is None
            and not profile.graph_native_explicit_field
        ):
            raise ProductionReadinessError(
                "field graph requires complete node parameters and ports"
            )
        return profile

    def node_id(self, component: str) -> str | None:
        for node in self.graph.nodes:
            if node.component == component:
                return node.node_id
        return None

    @property
    def graph_native_blackbox(self) -> bool:
        """Whether a blackbox graph contains its complete minimum contract."""
        if self.shape is not ExecutionShape.BLACKBOX:
            return False
        node = next(node for node in self.graph.nodes if node.component == "LSTMBlackbox")

        def variable_list(name: str) -> bool:
            value = node.parameters.get(name)
            if (
                not isinstance(value, list)
                or not value
                or not all(isinstance(item, str) and item.strip() for item in value)
            ):
                return False
            normalized = [item.strip() for item in value]
            return len(set(normalized)) == len(normalized)

        return (
            node.input_ports == ("training_data",)
            and variable_list("input_variables")
            and variable_list("output_variables")
        )

    @property
    def graph_native_explicit_field(self) -> bool:
        """Whether the staged POD/GNN/decoder graph has a complete data contract."""
        if (
            self.shape is not ExecutionShape.FIELD_SURROGATE
            or self.node_id("FieldSurrogate") is not None
        ):
            return False
        nodes = {node.component: node for node in self.graph.nodes}
        pod = nodes["PODReducer"]
        network = nodes["GNNTopologyModel"]
        decoder = nodes["PODDecoder"]

        def variable_list(name: str) -> bool:
            value = network.parameters.get(name)
            if (
                not isinstance(value, list)
                or not value
                or not all(isinstance(item, str) and item.strip() for item in value)
            ):
                return False
            normalized = [item.strip() for item in value]
            return len(set(normalized)) == len(normalized)

        return (
            pod.input_ports == ("snapshots",)
            and pod.output_ports == ("coefficients",)
            and len(network.input_ports) == 2
            and set(network.input_ports) == {"coefficients", "conditions"}
            and network.output_ports == ("predicted_coefficients",)
            and decoder.input_ports == ("coefficients",)
            and decoder.output_ports == ("reconstructed_field",)
            and variable_list("condition_variables")
            and variable_list("field_variables")
        )

    def stage_id(self, component: str) -> str | None:
        node_id = self.node_id(component)
        if node_id is None:
            return None
        for stage in self.plan.stages:
            if node_id in stage.node_ids:
                return stage.stage_id
        return None

    def event_context(self, component: str) -> dict[str, str]:
        node_id = self.node_id(component)
        stage_id = self.stage_id(component)
        return {
            key: value
            for key, value in {
                "stage_id": stage_id,
                "node_id": node_id,
                "component": component,
            }.items()
            if value is not None
        }
