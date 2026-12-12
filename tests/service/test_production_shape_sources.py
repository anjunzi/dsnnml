"""Source-aware production preflight: real bounded CPU preview plus fault guards."""

import copy
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.model_graph import ModelGraph
from dsnnml.inference.storage_scope import require_independent_path
from dsnnml.service.app import create_app
from dsnnml.service.production_shape_sources import production_shape_sources
from tests.service.test_cnn_temporal_graph import recipe
from tests.service.test_cnn_temporal_source import body, files
from tests.service.test_cnn_temporal_source import trained_source as trained_source


def test_real_source_preflight_explains_frozen_graph_and_preserves_source(trained_source, tmp_path):
    request = body(tmp_path)
    before = files(trained_source)
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        source_preview = client.post(f"/jobs/{trained_source.name}/cnn-temporal-source/validate", json=request)
        assert source_preview.status_code == 200 and source_preview.json()["valid"], source_preview.text
        identity = source_preview.json()["report"]["source"]["source_identity"]
        graph = recipe(trained_source.name, identity, request["parameters"])
        production = dict(name="Shape source preview", recipe_snapshot=graph,
            data_bindings={"cnn.training_data": request["artifact"]}, device="cpu", requested_delivery_format="onnx",
            delivery_options=dict(onnx_simplify=False, fmu_readiness_check=False))
        jobs = client.get("/jobs").json()
        orders = client.get("/production-orders").json()
        response = client.post("/production-orders/validate", json=production)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["valid"] and result["submission_ready"], result
        shape = result["shape_validation"]
        assert shape["status"] == "passed", shape
        assert shape["report"]["output_shapes"] == {"next_targets": ["B", 1]}
        assert shape["report"]["source_bindings"]["cnn"]["weights_verified"] is False
        evidence = shape["source_evidence"][0]
        assert evidence["weights_verified"] and evidence["dataset_rechecked"]
        assert evidence["source_job_id"] == trained_source.name and evidence["source_identity"] == identity
        assert len(evidence["artifact_digests"]) == 4 and not evidence["error_codes"]
        assert shape["input_shapes"]["cnn.training_data.grids"] == source_preview.json()["report"]["data"]["grids_shape"]
        # Wrong source pin must not silently become a guessed default backbone.
        invalid = copy.deepcopy(production)
        invalid["recipe_snapshot"]["nodes"][0]["parameters"]["expected_source_identity"] = "0" * 64
        response = client.post("/production-orders/validate", json=invalid)
        assert response.status_code == 200, response.text
        failed = response.json()["shape_validation"]
        assert failed["status"] == "warning" and failed["report"] is None
        assert not failed["source_evidence"][0]["weights_verified"]
        assert failed["source_evidence"][0]["error_codes"]
        assert client.get("/jobs").json() == jobs
        assert client.get("/production-orders").json() == orders
    assert files(trained_source) == before


def case():
    from scripts.generate_cnn_temporal_sample import sample_parameters

    graph = ModelGraph.from_dict(recipe("owned", "a" * 64, sample_parameters()))
    observed = dict(dataset_identity="b" * 64, grids_shape=[18, 2, 3, 4], targets_shape=[18, 1],
        frames=18, parameters=sample_parameters(), window_counts=dict(train=6, validation=3, test=3))
    reports = [dict(valid=True, binding_name="cnn.training_data", contract_id="cnn-grid-sequence-v1",
        artifact_checksum="sha256:" + "c" * 64, observed=observed)]
    source = dict(source_job_id="owned", source_identity="a" * 64, source_weights_verified=True,
        structure={"test_only": True}, **{key: "d" * 64 for key in
            ("order_sha256", "stage_sha256", "checkpoint_sha256", "model_sha256")})
    preview = dict(valid=True, report=dict(source=source, data={**observed, "file_sha256": "c" * 64}))
    return graph, {"cnn.training_data": {}}, reports, preview


@pytest.mark.parametrize("fault", ["source_id", "identity", "weights", "checksum", "dimensions", "windows",
                                  "dataset_identity", "targets", "frames", "parameters", "missing_key", "missing_structure"])
def test_cross_observation_mismatches_do_not_supply_source_models(tmp_path, monkeypatch, fault):
    from dsnnml.service import cnn_temporal_source_validation

    graph, bindings, reports, preview = case()
    if fault == "source_id":
        preview["report"]["source"]["source_job_id"] = "other"
    elif fault == "identity":
        preview["report"]["source"]["source_identity"] = "e" * 64
    elif fault == "weights":
        preview["report"]["source"]["source_weights_verified"] = False
    elif fault == "checksum":
        preview["report"]["data"]["file_sha256"] = "f" * 64
    elif fault == "dimensions":
        preview["report"]["data"]["grids_shape"] = [99, 2, 3, 4]
    elif fault == "windows":
        preview["report"]["data"]["window_counts"] = dict(train=1, validation=1, test=1)
    elif fault == "dataset_identity":
        preview["report"]["data"]["dataset_identity"] = "e" * 64
    elif fault == "targets":
        preview["report"]["data"]["targets_shape"] = [18, 2]
    elif fault == "frames":
        preview["report"]["data"]["frames"] = 19
    elif fault == "parameters":
        # case() intentionally shares nested dictionaries; isolate the injected
        # source-side mutation so the earlier observation remains unchanged.
        preview["report"]["data"]["parameters"] = {**preview["report"]["data"]["parameters"], "stride": 2}
    elif fault == "missing_key":
        preview["report"]["source"].pop("checkpoint_sha256")
    else:
        preview["report"]["source"].pop("structure")
    monkeypatch.setattr(cnn_temporal_source_validation, "cnn_temporal_source_report", lambda *args, **kwargs: preview)
    manager = SimpleNamespace(get=lambda _: {}, order_path=lambda _: tmp_path / "owned" / "order.json",
                              validate_storage_read=require_independent_path)
    result = production_shape_sources(manager, graph, bindings, reports)
    assert result["source_models"] == {}
    assert result["evidence"][0]["status"] == "warning"
    assert result["evidence"][0]["weights_verified"] is False
    assert not result["evidence"][0]["dataset_rechecked"]
    assert result["evidence"][0]["artifact_digests"] == {}
    expected = "CNN_TEMPORAL_SOURCE_FAILED" if fault in {"missing_key", "missing_structure"} else "SHAPE_SOURCE_OBSERVATION_MISMATCH"
    assert result["evidence"][0]["error_codes"] == [expected]


def test_source_observations_are_refreshed_and_returned_structure_is_owned(tmp_path, monkeypatch):
    from dsnnml.service import cnn_temporal_source_validation

    graph, bindings, reports, preview = case()
    original = copy.deepcopy((graph.to_dict(), bindings, reports, preview))
    calls = []

    def inspect(*args, **kwargs):
        calls.append(args)
        return preview

    monkeypatch.setattr(cnn_temporal_source_validation, "cnn_temporal_source_report", inspect)
    manager = SimpleNamespace(get=lambda _: {}, order_path=lambda _: tmp_path / "owned" / "order.json",
                              validate_storage_read=require_independent_path)
    first = production_shape_sources(manager, graph, bindings, reports)
    assert first["evidence"][0]["status"] == "passed"
    assert first["evidence"][0]["weights_verified"] and first["evidence"][0]["dataset_rechecked"]
    first["source_models"]["cnn"]["structure"]["test_only"] = "caller edit"
    assert (graph.to_dict(), bindings, reports, preview) == original
    preview["report"]["data"]["file_sha256"] = "f" * 64
    second = production_shape_sources(manager, graph, bindings, reports)
    assert len(calls) == 2
    assert second["source_models"] == {}
    assert second["evidence"][0]["error_codes"] == ["SHAPE_SOURCE_OBSERVATION_MISMATCH"]
    assert not second["evidence"][0]["weights_verified"]
    assert not second["evidence"][0]["dataset_rechecked"]
    assert second["evidence"][0]["artifact_digests"] == {}
    assert (graph.to_dict(), bindings, reports) == original[:3]
    assert first["evidence"][0]["status"] == "passed"  # historical report is not rewritten


@pytest.mark.parametrize("code", ["CNN_TEMPORAL_SOURCE_BUSY", "CNN_TEMPORAL_SOURCE_TIMEOUT", "CNN_TEMPORAL_SOURCE_FAILED"])
def test_source_limits_remain_visible_no_retry_or_dispatch(tmp_path, monkeypatch, code):
    from dsnnml.service import cnn_temporal_source_validation

    graph, bindings, reports, _ = case()
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        return cnn_temporal_source_validation._failure(code)
    monkeypatch.setattr(cnn_temporal_source_validation, "cnn_temporal_source_report", fail)
    manager = SimpleNamespace(get=lambda _: {}, order_path=lambda _: tmp_path / "owned" / "order.json",
                              validate_storage_read=require_independent_path)
    result = production_shape_sources(manager, graph, bindings, reports)
    assert result["source_models"] == {} and calls == [1]
    assert result["evidence"][0]["error_codes"] == [code]


@pytest.mark.parametrize("fault", ["failed_data", "wrong_binding", "wrong_contract", "duplicate", "missing_source"])
def test_unverified_data_or_unknown_owned_source_never_starts_preview(monkeypatch, fault):
    from dsnnml.service import cnn_temporal_source_validation

    graph, bindings, reports, _ = case()
    if fault == "failed_data":
        reports[0]["valid"] = False
    elif fault == "wrong_binding":
        reports[0]["binding_name"] = "other.training_data"
    elif fault == "wrong_contract":
        reports[0]["contract_id"] = "grid-supervised-v1"
    elif fault == "duplicate":
        reports.append(copy.deepcopy(reports[0]))
    def forbidden(*args):
        pytest.fail("must not start source preview")
    monkeypatch.setattr(cnn_temporal_source_validation, "cnn_temporal_source_report", forbidden)
    manager = SimpleNamespace(get=lambda _: None, order_path=forbidden)
    result = production_shape_sources(manager, graph, bindings, reports)
    if fault == "missing_source":
        assert result["evidence"][0]["error_codes"] == ["CNN_TEMPORAL_SOURCE_NOT_FOUND"]
    else:
        assert result is None
