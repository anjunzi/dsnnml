import pyarrow as pa
import pytest

from dsnnml.service import transition_data as module
from dsnnml.service.sensitivity_source import _digest
from tests.service.test_coverage_parquet import request


def args(tmp_path):
    artifact = request(tmp_path, pa.table({"t": [1e9, 1e9 + .25, 1e9 + .5], "x": [1., 2., 3.]}))["artifact"]
    ref = dict(job_id="source", model_sha256="a" * 64, input_names=["x"], input_units=["1"],
               output_names=["y"], output_units=["1"])
    return dict(high=ref, low=ref, artifact=artifact, input_columns=["x"], time_column="t",
                row_start=1, row_stop=3, window=dict(t_start=1e9, t_end=1e9 + 1, smoothness="c1"))


def test_physical_selection_preserves_time_precision(tmp_path, monkeypatch):
    value = args(tmp_path)
    seen = []

    def evaluate(manager, high, low, inputs, times, window, **kwargs):
        seen.append((inputs, times))
        return {"injected": True}

    monkeypatch.setattr(module, "evaluate_transition_sources", evaluate)
    report = module.evaluate_transition_parquet(None, **value)
    assert seen == [([[2.], [3.]], [1e9 + .25, 1e9 + .5])]
    assert report["dataset"]["checksum"] == value["artifact"]["checksum"]
    assert report["dataset"]["columns"] == ["x", "t"]
    assert report["dataset_binding_verified"] and not report["physical_semantics_verified"]
    assert report["input_request_sha256"] == _digest(value)
    assert report["report_sha256"] == _digest({k: v for k, v in report.items() if k != "report_sha256"})


def test_mutated_file_never_returns_verified_report(tmp_path, monkeypatch):
    value = args(tmp_path)

    def change(*args, **kwargs):
        (tmp_path / "timeseries.parquet").write_bytes(b"changed")
        return {}

    monkeypatch.setattr(module, "evaluate_transition_sources", change)
    with pytest.raises(ValueError):
        module.evaluate_transition_parquet(None, **value)


@pytest.mark.parametrize("change", [{"time_column": "x"}, {"time_column": "missing"},
                                  {"input_columns": ["x", "x"]}, {"row_stop": 2049}])
def test_invalid_selection_before_execution(tmp_path, monkeypatch, change):
    value = args(tmp_path)
    value.update(change)
    monkeypatch.setattr(module, "evaluate_transition_sources", lambda *a, **k: pytest.fail("executed invalid mapping"))
    with pytest.raises(ValueError):
        module.evaluate_transition_parquet(None, **value)
