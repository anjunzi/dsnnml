"""Production execution profiles compiled from a validated model graph."""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass
from enum import Enum

from dsnnml.domain.model_graph import (
    ComponentKind,
    ExecutionPlan,
    ModelGraph,
    TrainingMode,
)


class ExecutionShape(str, Enum):  # noqa: UP042 -- Preserve qualified Python display and plain JSON value.
    def __format__(self, format_spec):
        # Python 3.8 otherwise formats the str mixin value, unlike Python 3.12.
        return format(str(self), format_spec)

    BLACKBOX = "blackbox"
    FIELD_SURROGATE = "field_surrogate"
    REDUCTION = "reduction"
    RECONSTRUCTION = "reconstruction"
    ANOMALY_DETECTION = "anomaly_detection"
    MODAL_COMPENSATION = "modal_compensation_v1"
    GRID_REGRESSION = "grid_regression"
    IMAGE_CLASSIFICATION = "image_classification_v1"
    CNN_TEMPORAL = "cnn_temporal_v1"  # Controlled frozen CNN -> LSTM, not arbitrary compositions.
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
        from dsnnml.domain.image_classification import COMPONENT, image_training_parameters

        if any(node.component == COMPONENT for node in graph.nodes):
            node = graph.nodes[0]
            if (len(graph.nodes) != 1 or graph.edges or graph.output_node != node.node_id
                    or graph.training_mode is not TrainingMode.STAGED
                    or node.kind is not ComponentKind.NEURAL_NETWORK or not node.trainable
                    or node.input_ports != ("training_data",) or node.output_ports != ("predictions",)):
                raise ProductionReadinessError("image classification requires one staged trainable training_data → predictions node")
            try:
                image_training_parameters(node.parameters)
            except (TypeError, ValueError) as exc:
                raise ProductionReadinessError(str(exc)) from exc
            return cls(shape=ExecutionShape.IMAGE_CLASSIFICATION, graph=graph, plan=plan)
        for node in graph.nodes:
            if node.component == "LSTMBlackbox" and "checkpoint_interval_batches" in node.parameters:
                interval = node.parameters["checkpoint_interval_batches"]
                if type(interval) is not int or interval < 0:
                    raise ProductionReadinessError("checkpoint_interval_batches must be a nonnegative integer")
                if interval:
                    from dsnnml.domain.lstm_incremental import lstm_candidate_node

                    try:
                        if {item.component for item in graph.nodes} == {"PODReducer", "LSTMBlackbox", "PODDecoder"}:
                            from dsnnml.domain.temporal_incremental import temporal_candidate_nodes

                            temporal_candidate_nodes(graph)
                        elif {item.component for item in graph.nodes} == {"CNNFieldEncoder", "LSTMBlackbox"}:
                            from dsnnml.domain.cnn_temporal_graph import (
                                normalize_cnn_temporal_recipe,
                            )

                            normalize_cnn_temporal_recipe(graph.to_dict())
                        else:
                            lstm_candidate_node(graph)
                    except ValueError as exc:
                        raise ProductionReadinessError(str(exc)) from exc
        for node in graph.nodes:
            if "component_definition" not in node.parameters:
                continue
            if node.component == "LSTMBlackbox":
                if {item.component for item in graph.nodes} == {"CNNFieldEncoder", "LSTMBlackbox"}:
                    from dsnnml.domain.cnn_temporal_graph import normalize_cnn_temporal_recipe

                    try:
                        normalize_cnn_temporal_recipe(graph.to_dict())
                    except ValueError as exc:
                        raise ProductionReadinessError(str(exc)) from exc
                    continue
                if {item.component for item in graph.nodes} == {"PODReducer", "LSTMBlackbox", "PODDecoder"}:
                    from dsnnml.domain.temporal_incremental import temporal_candidate_nodes

                    try:
                        temporal_candidate_nodes(graph)
                    except ValueError as exc:
                        raise ProductionReadinessError(str(exc)) from exc
                    continue
                if len(graph.nodes) != 1:
                    from dsnnml.domain.lstm_incremental import lstm_candidate_node

                    try:
                        lstm_candidate_node(graph)
                    except ValueError as exc:
                        raise ProductionReadinessError(str(exc)) from exc
                elif (graph.training_mode is not TrainingMode.STAGED
                        or node.kind is not ComponentKind.NEURAL_NETWORK or not node.trainable
                        or node.input_ports != ("training_data",) or node.output_ports != ("predictions",)):
                    raise ProductionReadinessError("custom LSTM requires a standalone staged network or one fixed physics constraint")
                from dsnnml.domain.lstm_architecture import lstm_definition_for_parameters

                try:
                    lstm_definition_for_parameters(node.parameters)
                except ValueError as exc:
                    raise ProductionReadinessError(str(exc)) from exc
            elif node.component == "TransformerAnomalyDetector":
                if (len(graph.nodes) != 1 or graph.training_mode is not TrainingMode.STAGED
                        or node.kind is not ComponentKind.NEURAL_NETWORK or not node.trainable
                        or node.input_ports != ("training_data",) or node.output_ports != ("anomaly_scores",)):
                    raise ProductionReadinessError("custom Transformer requires standalone staged anomaly detection")
                from dsnnml.domain.transformer_architecture import (
                    transformer_definition_for_parameters,
                )

                try:
                    transformer_definition_for_parameters({k: v for k, v in node.parameters.items() if k != "hpo"})
                except ValueError as exc:
                    raise ProductionReadinessError(str(exc)) from exc
            elif node.component == "GNNTopologyModel":
                from dsnnml.domain.gnn_architecture import (
                    gnn_architecture_plan,
                    resolve_gnn_parameters,
                )
                from dsnnml.domain.gnn_incremental import field_candidate_nodes

                try:
                    pod, network, _ = field_candidate_nodes(graph)
                    resolved = resolve_gnn_parameters(network.parameters)
                    variables = resolved.get("condition_variables")
                    fields = resolved.get("field_variables")
                    if not isinstance(variables, list) or not variables or not isinstance(fields, list) or not fields:
                        raise ValueError("custom GNN requires condition_variables and field_variables")
                    from dsnnml.domain.pod_identity import resolve_field_pod_parameters

                    pod_parameters = resolve_field_pod_parameters(pod.parameters)
                    gnn_architecture_plan(resolved["component_definition"], cond_dim=len(variables),
                        n_rings=resolved.get("n_rings", 8), n_sectors=resolved.get("n_sectors", 24),
                        n_vars=resolved.get("n_vars", len(fields)), pod_modes=pod_parameters.get("n_modes") or 1)
                except ValueError as exc:
                    raise ProductionReadinessError(str(exc)) from exc
            elif node.component in {"PODReducer", "DMDReducer", "KrylovReducer", "BalancedTruncationReducer", "RBFLifter"}:
                from dsnnml.domain.algorithm_definition import resolve_algorithm_parameters

                if node.component == "PODReducer" and len(graph.nodes) != 1:
                    if {item.component for item in graph.nodes} == {"PODReducer", "LSTMBlackbox", "PODDecoder"}:
                        from dsnnml.domain.temporal_incremental import temporal_candidate_nodes

                        try:
                            temporal_candidate_nodes(graph)
                        except ValueError as exc:
                            raise ProductionReadinessError(str(exc)) from exc
                        continue
                    from dsnnml.domain.gnn_incremental import field_candidate_nodes
                    from dsnnml.domain.pod_identity import resolve_field_pod_parameters

                    try:
                        _, network, decoder = field_candidate_nodes(graph)
                        if decoder.parameters or "component_definition" not in network.parameters:
                            raise ValueError("derived field POD requires custom GNN and empty decoder")
                        resolve_field_pod_parameters(node.parameters)
                    except ValueError as exc:
                        raise ProductionReadinessError(str(exc)) from exc
                    continue
                if len(graph.nodes) != 1 or graph.training_mode is not TrainingMode.STAGED:
                    raise ProductionReadinessError("custom algorithm definition requires standalone staged execution")
                try:
                    resolve_algorithm_parameters(node.component, node.parameters)
                except ValueError as exc:
                    raise ProductionReadinessError(str(exc)) from exc
            elif node.component == "SACAgent":
                from dsnnml.domain.sac_contract import sac_parameters

                if len(graph.nodes) != 1 or graph.training_mode is not TrainingMode.STAGED:
                    raise ProductionReadinessError("custom SAC requires standalone staged execution")
                try:
                    sac_parameters(node.parameters)
                except ValueError as exc:
                    raise ProductionReadinessError(str(exc)) from exc
            elif node.component != "CNNFieldEncoder":
                raise ProductionReadinessError("component_definition is not supported by this component")
        components = {
            node.component
            for node in graph.nodes
            if node.kind not in (ComponentKind.PHYSICS_CONSTRAINT, ComponentKind.OUTPUT)
        }
        component_counts: _typing.Dict[str, int] = {}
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
            "PODIdentification",
            "PODProjection",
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
            "PODIdentification",
            "PODProjection",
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
            "ModalTruncationCompensator",
            "CNNFieldEncoder",
            "JointTemporalField",
            "SACAgent",
        }
        unsupported = sorted(components - allowed)
        if unsupported:
            raise ProductionReadinessError(
                "components are not wired into production: " + ", ".join(unsupported)
            )

        if components == {"ModalTruncationCompensator"}:
            from dsnnml.domain.modal_parameters import validate_modal_parameters

            node = graph.nodes[0]
            if (
                len(graph.nodes) != 1 or graph.edges
                or graph.training_mode is not TrainingMode.STAGED
                or node.kind is not ComponentKind.NEURAL_NETWORK
                or not node.trainable
                or node.input_ports != ("training_data",)
                or node.output_ports != ("high_coefficients",)
            ):
                raise ProductionReadinessError(
                    "ModalTruncationCompensator requires one staged trainable "
                    "training_data -> high_coefficients node"
                )
            try:
                validate_modal_parameters(node.parameters)
            except ValueError as exc:
                raise ProductionReadinessError(str(exc)) from exc
            shape = ExecutionShape.MODAL_COMPENSATION
        elif components == {"SACAgent"}:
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
        elif components == {"CNNFieldEncoder", "LSTMBlackbox"}:
            from dsnnml.domain.cnn_temporal_graph import normalize_cnn_temporal_recipe

            try:
                normalize_cnn_temporal_recipe(graph.to_dict())
            except (ValueError, TypeError, KeyError) as exc:
                raise ProductionReadinessError(str(exc)) from exc
            shape = ExecutionShape.CNN_TEMPORAL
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
            from dsnnml.domain.cnn_geometry import spatial_shape
            try:
                spatial_shape(node.parameters)
            except ValueError as exc:
                raise ProductionReadinessError(str(exc)) from exc
            shape = ExecutionShape.GRID_REGRESSION
            from dsnnml.domain.cnn_architecture import validate_cnn_design_parameters

            try:
                validate_cnn_design_parameters(node.parameters)
            except ValueError as exc:
                raise ProductionReadinessError(str(exc)) from exc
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
            if "hpo" in node.parameters:
                from dsnnml.domain.anomaly_search import plan_anomaly_parameters
                try:
                    plan_anomaly_parameters(node.parameters)
                except (ValueError, TypeError) as exc:
                    raise ProductionReadinessError(str(exc)) from exc
            interval = node.parameters.get("checkpoint_interval_batches", 0)
            if type(interval) is not int or interval < 0:
                raise ProductionReadinessError("checkpoint_interval_batches must be a nonnegative integer")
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
            if node.component == "PODIdentification":
                import math

                from dsnnml.domain.pod_identification_ports import identification_ports

                identification_ports(node.input_ports)
                period = node.parameters.get("sample_period_seconds")
                if (graph.training_mode is not TrainingMode.STAGED or graph.edges or node.trainable
                        or node.output_ports != ("identification",) or set(node.parameters) != {"sample_period_seconds"}
                        or isinstance(period, bool) or not isinstance(period, (int, float))
                        or not math.isfinite(period) or period <= 0):
                    raise ProductionReadinessError("PODIdentification requires standalone staged non-gradient basis/training_N/evaluation_N -> identification and positive period")
                return cls(shape=ExecutionShape.REDUCTION, graph=graph, plan=plan)
            if node.component == "PODProjection":
                import math

                period = node.parameters.get("sample_period_seconds")
                if (graph.training_mode is not TrainingMode.STAGED or graph.edges or node.trainable
                        or node.input_ports != ("source", "basis", "trajectory")
                        or node.output_ports != ("projection",)
                        or set(node.parameters) != {"sample_period_seconds"}
                        or isinstance(period, bool) or not isinstance(period, (int, float))
                        or not math.isfinite(period) or period <= 0):
                    raise ProductionReadinessError("PODProjection requires standalone staged non-trainable source/basis/trajectory -> projection with a positive numeric period")
                return cls(shape=ExecutionShape.REDUCTION, graph=graph, plan=plan)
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
            if node.component == "FieldSurrogate":
                if "incremental" in node.parameters:
                    from dsnnml.domain.field_incremental import field_candidate_budget

                    try:
                        if len(graph.nodes) != 1 or graph.training_mode is not TrainingMode.STAGED:
                            raise ValueError("FieldSurrogate candidate requires the fixed staged recipe")
                        field_candidate_budget(node.parameters)
                    except ValueError as exc:
                        raise ProductionReadinessError(str(exc)) from exc
                elif "seed" in node.parameters:
                    raise ProductionReadinessError("FieldSurrogate seed is a candidate-only parameter")
                continue
            if shape is ExecutionShape.TEMPORAL_FIELD and node.component == "LSTMBlackbox" and "incremental" in node.parameters:
                continue  # Exact temporal recipe/spec was validated above, not the independent LSTM contract.
            if node.component == "GNNTopologyModel" and "incremental" not in node.parameters:
                if any(key in node.parameters for key in ("batch_size", "seed", "checkpoint_interval_batches")):
                    raise ProductionReadinessError("GNN batch_size, seed and checkpoint_interval_batches are candidate-only parameters")
            if node.component == "GNNTopologyModel" and "incremental" in node.parameters:
                interval = node.parameters.get("checkpoint_interval_batches", 0)
                if type(interval) is not int or interval < 0:
                    raise ProductionReadinessError("GNN checkpoint_interval_batches must be a nonnegative integer")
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
            if node.component == "LSTMBlackbox" and shape is ExecutionShape.BLACKBOX:
                from dsnnml.domain.incremental import validate_incremental
                from dsnnml.domain.lstm_incremental import lstm_candidate_node

                try:
                    lstm_candidate_node(graph)
                    validate_incremental(node.parameters["incremental"], node.parameters, node.component)
                except ValueError as exc:
                    raise ProductionReadinessError(str(exc)) from exc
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

    def node_id(self, component: str) -> _typing.Union[str, None]:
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

    def stage_id(self, component: str) -> _typing.Union[str, None]:
        node_id = self.node_id(component)
        if node_id is None:
            return None
        for stage in self.plan.stages:
            if node_id in stage.node_ids:
                return stage.stage_id
        return None

    def event_context(self, component: str) -> _typing.Dict[str, str]:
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
