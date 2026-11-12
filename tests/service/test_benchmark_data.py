import pyarrow as pa
import pytest

from dsnnml.service import benchmark_data as module
from dsnnml.service.sensitivity_source import _digest
from tests.inference.test_benchmark import case
from tests.service.test_coverage_parquet import request


def args(tmp_path):
    ref = request(tmp_path, pa.table({"target": [8., 1., 4.], "b": [2., 1., 1.], "a": [2., 0., 1.]}))["artifact"]
    specification = case()
    for key in ("inputs", "targets"):
        specification.pop(key)
    return dict(artifact=ref, input_columns=["a", "b"], target_column="target", row_start=0, row_stop=3, case=specification)


def test_exact_physical_values_and_pinned_evidence(tmp_path, monkeypatch):
    value = args(tmp_path)
    seen = []
    def evaluate(manager, job, digest, cases, **kwargs):
        seen.extend(cases)
        return {"injected": True}
    monkeypatch.setattr(module, "evaluate_benchmark_source", evaluate)
    report = module.evaluate_benchmark_parquet(None, "source", "a" * 64, **value)
    assert seen[0]["inputs"] == [[2., 2.], [0., 1.], [1., 1.]]
    assert seen[0]["targets"] == [8., 1., 4.]
    assert report["dataset_binding_verified"] and not report["independent_holdout_verified"]
    assert report["dataset"]["checksum"] == value["artifact"]["checksum"]
    assert report["report_sha256"] == _digest({k: v for k, v in report.items() if k != "report_sha256"})


def test_change_during_evaluation_rejected(tmp_path, monkeypatch):
    value = args(tmp_path)
    def change(*args, **kwargs):
        (tmp_path / "timeseries.parquet").write_bytes(b"changed")
        return {}
    monkeypatch.setattr(module, "evaluate_benchmark_source", change)
    with pytest.raises(ValueError):
        module.evaluate_benchmark_parquet(None, "source", "a" * 64, **value)


@pytest.mark.parametrize("change", [{"target_column": "a"}, {"input_columns": ["a", "a"]},
                                  {"target_column": "missing"}, {"row_stop": 2049}])
def test_bad_mapping_never_evaluates(tmp_path, monkeypatch, change):
    value = args(tmp_path)
    value.update(change)
    monkeypatch.setattr(module, "evaluate_benchmark_source", lambda *a, **k: pytest.fail("bad selection evaluated"))
    with pytest.raises(ValueError):
        module.evaluate_benchmark_parquet(None, "source", "a" * 64, **value)
