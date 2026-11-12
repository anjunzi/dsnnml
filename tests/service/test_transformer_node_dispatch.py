"""Production registration preserves ordinary training and rejects retry bypass."""

from dataclasses import replace

import pytest

from dsnnml.service import anomaly_execution, anomaly_search_execution
from dsnnml.service.runner import build_production_node_runner
from tests.service.test_anomaly_execution import _context
from tests.service.test_anomaly_search_execution import context


def test_ordinary_node_forwards_unchanged(tmp_path, monkeypatch):
    source = _context(tmp_path / "ordinary")
    marker = object()
    def ordinary(received):
        assert received is source
        return marker
    def forbidden(*args, **kwargs):
        raise AssertionError("ordinary node cannot enter search")
    monkeypatch.setattr(anomaly_execution, "execute_transformer_anomaly", ordinary)
    monkeypatch.setattr(anomaly_search_execution, "execute_anomaly_search", forbidden)
    assert build_production_node_runner(source.component).run(source) is marker


def test_search_retry_rejected_without_supervised_adapter(tmp_path, monkeypatch):
    source = context(tmp_path)
    source = replace(source, runtime=replace(source.runtime, metadata={"resume_source_run_id": "old"}))
    def forbidden(*args, **kwargs):
        raise AssertionError("retry cannot bypass persistent settlement")
    monkeypatch.setattr(anomaly_execution, "execute_transformer_anomaly", forbidden)
    monkeypatch.setattr(anomaly_search_execution, "execute_anomaly_search", forbidden)
    with pytest.raises(ValueError, match="service-owned supervised"):
        build_production_node_runner(source.component).run(source)
    assert not (source.runtime.local_workspace() / "anomaly-search").exists()


@pytest.mark.parametrize("invalid", [None, {}, {"max_trials": 1}])
def test_malformed_search_does_not_fall_back_to_ordinary(tmp_path, monkeypatch, invalid):
    source = context(tmp_path)
    source.payload["parameters"]["hpo"] = invalid
    def forbidden(*args, **kwargs):
        raise AssertionError("invalid search must not silently train an ordinary model")
    monkeypatch.setattr(anomaly_execution, "execute_transformer_anomaly", forbidden)
    with pytest.raises(ValueError, match="exact search_space"):
        build_production_node_runner(source.component).run(source)
