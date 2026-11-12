"""Pure mapping from successful preflight observations to existing Shape APIs."""

import copy

import pytest

from dsnnml.domain.graph_shapes import infer_graph_shapes
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.domain.model_shapes import infer_model_shapes
from dsnnml.domain.production_shapes import production_shape_report
from dsnnml.domain.reduction_geometry import snapshot_training_rows


def single(component, parameters, port="training_data"):
    return ModelGraph.from_dict(dict(graph_id="production-shape", name="Production Shape", output_node="network",
        nodes=[dict(node_id="network", component=component, kind="neural_network", trainable=True,
                    input_ports=[port], output_ports=["predictions"], parameters=parameters)]))


def observation(contract, observed, binding="network.training_data", valid=True):
    return dict(binding_name=binding, contract_id=contract, observed=observed, valid=valid,
                artifact_checksum="sha256:" + "a" * 64)


CASES = [
    ("CNNFieldEncoder", dict(input_variables=["p", "t"], output_variables=["y"], channels=[4], epochs=2),
     "grid-supervised-v1", dict(members={"train_grids": {"shape": [8, 2, 4, 5]}}), "forward", {"spatial_shape": [4, 5]}),
    ("TransformerAnomalyDetector", dict(sensor_variables=["a", "b"], seq_len=3, d_model=8, n_heads=2, n_layers=1, ffn_dim=8),
     "window-anomaly-v1", dict(seq_len=3), "forward", {"sequence_length": 3}),
    ("PODReducer", dict(n_modes=2, columns=["a", "b", "c"]),
     "field-snapshots-v1", dict(rows=10, field_columns=["a", "b", "c"]), "forward", dict(features=3, fit_samples=8)),
    ("DMDReducer", dict(n_modes=2, dt=.2),
     "field-snapshots-v1", dict(rows=10, field_columns=["a", "b", "c"]), "predict", dict(features=3, fit_samples=8, prediction_steps=10)),
    ("RBFLifter", {}, "rbf-interpolation-v1", dict(source_points=3, target_points=2, coordinate_dimensions=2, fit_samples=4),
     "forward", dict(source_points=3, target_points=2, coordinate_dim=2, fit_samples=4)),
    ("KrylovReducer", dict(order=2), "continuous-lti-v1", dict(states=4, inputs=1, outputs=1),
     "reduce", dict(states=4, inputs=1, outputs=1)),
    ("BalancedTruncationReducer", dict(order=2), "continuous-lti-v1", dict(states=4, inputs=2, outputs=2),
     "reduce", dict(states=4, inputs=2, outputs=2)),
    ("SACAgent", dict(hidden=4), "offline-control-v1", dict(states=2, actions=1),
     "networks", dict(state_dim=2, action_dim=1)),
    ("ModalTruncationCompensator", dict(n_low=1, hidden=4), "modal-supervision-npz-v1", dict(basis_shape=[3, 2]),
     "forward", dict(features=3, pod_modes=2)),
]


@pytest.mark.parametrize("component,parameters,contract,observed,mode,dimensions", CASES)
def test_existing_model_kernel_is_reused_exactly(component, parameters, contract, observed, mode, dimensions):
    graph = single(component, parameters)
    reports = [observation(contract, observed)]
    before = copy.deepcopy((graph.to_dict(), reports))
    result = production_shape_report(graph, reports)
    assert result["status"] == "passed", result
    assert result["scope"] == "model" and result["task_dimensions"] == dimensions
    filtered = {k: v for k, v in parameters.items() if k not in result["ignored_parameters"]["network"]}
    assert result["report"] == infer_model_shapes(component, filtered, dimensions, mode=mode)
    assert result["dataset_evidence"] == [{k: reports[0][k] for k in ("binding_name", "contract_id", "artifact_checksum")}]
    assert not result["dispatch_authorized"] and not result["side_effects"]
    assert (graph.to_dict(), reports) == before


@pytest.mark.parametrize("joint", [False, True])
def test_temporal_graph_observations_reuse_full_existing_graph_kernel(joint):
    from tests.domain.test_temporal_graph_shapes import request

    raw = request(joint=joint)["graph"]
    graph = ModelGraph.from_dict(raw)
    binding = "joint.training_data" if joint else "pod.snapshots"
    reports = [observation("same-grid-temporal-v1", dict(snapshots_shape=[40, 3, 2]), binding)]
    result = production_shape_report(graph, reports)
    assert result["status"] == "passed", result
    assert result["report"]["output_shapes"] == {"next_field": ["B", 6]}
    assert result["report"] == infer_graph_shapes(graph.to_dict(), {}, result["input_shapes"])
    assert result["report"]["window_counts"] == {"train": 25, "validation": 3, "test": 3}


def test_field_template_observations_do_not_guess_missing_spatial_axes():
    from tests.domain.test_field_template_shapes import request

    body = request()
    graph = ModelGraph.from_dict(body["graph"])
    missing = production_shape_report(graph, [])
    assert missing["status"] == "warning" and missing["report"] is None
    shapes = {key.rsplit(".", 1)[-1]: {"shape": value} for key, value in body["input_shapes"].items()}
    report = observation("temporal-field-surrogate-v1", dict(members=shapes), "surrogate.training_data")
    result = production_shape_report(graph, [report])
    assert result["status"] == "passed", result
    assert result["report"] == infer_graph_shapes(graph.to_dict(), {}, result["input_shapes"])
    assert result["report"]["output_shapes"] == {"dense_field": ["B", 2, 18]}


def test_blackbox_uses_observed_rows_not_batch_or_window_count():
    from tests.domain.test_blackbox_graph_shapes import body

    graph = ModelGraph.from_dict(body()["graph"])
    result = production_shape_report(graph, [observation("timeseries-supervised-v1", dict(rows=20))])
    assert result["status"] == "passed", result
    assert result["report"]["output_shapes"] == {"predictions": ["B", 2, 3]}
    assert result["report"]["window_counts"] == {}
    assert result["input_shapes"]["network.training_data.input_variables"] == [20, 3]


def test_field_gnn_rows_do_not_become_fitted_rank():
    from tests.domain.test_graph_shapes import graph as make_graph

    raw = make_graph()
    raw["nodes"][0]["parameters"].pop("n_modes", None)
    graph = ModelGraph.from_dict(raw)
    observed = dict(members={"fields": {"shape": [20, 6]}, "conditions": {"shape": [20, 2]}})
    reports = [observation("annulus-field-pairs-v1", observed, "pod.snapshots"),
               observation("annulus-field-pairs-v1", observed, "gnn.conditions")]
    result = production_shape_report(graph, reports)
    assert result["status"] == "passed", result
    assert result["report"]["parameter_count"] is None
    assert result["report"]["shape_status"] == "data_dependent"


@pytest.mark.parametrize("mutation", ["invalid", "wrong_binding", "wrong_contract", "missing", "duplicate"])
def test_untrusted_or_failed_observations_never_produce_fitted_shapes(mutation):
    graph = single("SACAgent", {"hidden": 4})
    reports = [observation("offline-control-v1", dict(states=2, actions=1))]
    if mutation == "invalid":
        reports[0]["valid"] = False
    elif mutation == "wrong_binding":
        reports[0]["binding_name"] = "other.training_data"
    elif mutation == "wrong_contract":
        reports[0]["contract_id"] = "grid-supervised-v1"
    elif mutation == "missing":
        reports[0]["observed"].pop("states")
    else:
        reports.append(copy.deepcopy(reports[0]))
    result = production_shape_report(graph, reports)
    assert result["status"] == "warning" and result["report"] is None
    assert result["unresolved_fields"] and not result["dispatch_authorized"]


@pytest.mark.parametrize("component", ["PODProjection", "PODIdentification", "not_supported"])
def test_special_sources_and_unsupported_models_remain_explicitly_unresolved(component):
    result = production_shape_report(single(component, {}), [])
    assert result["status"] == "warning" and result["report"] is None and result["unresolved_fields"]


def test_frozen_cnn_requires_real_source_observation_not_default_backbone():
    from tests.domain.test_cnn_temporal_shapes import request

    raw = request()["graph"]
    result = production_shape_report(ModelGraph.from_dict(raw), [])
    assert result["status"] == "warning" and result["report"] is None
    assert "source_models" in result["unresolved_fields"][0]


@pytest.mark.parametrize("dim", [None, 1, 2, 3])
def test_frozen_cnn_observation_mapping_reuses_graph_kernel_in_every_spatial_rank(dim):
    from dsnnml.domain.cnn_geometry import spatial_shape
    from tests.domain.test_cnn_temporal_shapes import request

    raw = request(dim)
    graph = ModelGraph.from_dict(raw["graph"])
    structure = raw["source_models"]["cnn"]["structure"]
    observed = dict(grids_shape=[18, 2, *spatial_shape(structure)], targets_shape=[18, 2], frames=18)
    data = [observation("cnn-grid-sequence-v1", observed, "cnn.training_data")]
    # Internal observation mapping only; real source evidence is exercised by HTTP tests.
    sources = dict(source_models=raw["source_models"], evidence=[])
    before = copy.deepcopy((graph.to_dict(), data, sources))
    result = production_shape_report(graph, data, sources)
    assert result["status"] == "passed", result
    assert result["report"] == infer_graph_shapes(graph.to_dict(), {}, result["input_shapes"], source_models=raw["source_models"])
    assert result["report"]["output_shapes"] == {"next_targets": ["B", 2]}
    assert not result["report"]["source_bindings"]["cnn"]["weights_verified"]
    assert (graph.to_dict(), data, sources) == before


def test_static_budget_failure_does_not_masquerade_as_production_rejection():
    result = production_shape_report(single("CNNFieldEncoder", dict(input_variables=["x"], output_variables=["y"], channels=[999])), [])
    assert result["status"] == "warning" and not result["report"]["valid"]
    assert result["report"]["error_items"] and not result["dispatch_authorized"]


def test_search_baseline_is_not_the_selected_candidate():
    graph = single("TransformerAnomalyDetector", dict(sensor_variables=["a", "b"], seq_len=3, d_model=8,
        n_heads=2, n_layers=1, ffn_dim=8, hpo={"enabled": True}))
    report = observation("window-anomaly-search-v1", dict(seq_len=3))
    result = production_shape_report(graph, [report])
    assert result["status"] == "warning" and result["report"]["valid"]
    assert result["unresolved_fields"] == ["selected_search_candidate"]


@pytest.mark.parametrize("samples", [3, 4, 5, 10, 99])
@pytest.mark.parametrize("component", ["PODReducer", "DMDReducer"])
def test_shared_training_partition_preserves_original_arithmetic(samples, component):
    import math

    expected = min(samples - 1, max(2, int(math.floor(samples * .8))))
    if component == "DMDReducer":
        expected = max(3, expected)
    assert snapshot_training_rows(samples, component) == expected
