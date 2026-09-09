from __future__ import annotations

import pytest

from scripts.probe_cnn_training_capacity import probe


@pytest.mark.parametrize("kwargs", [
    {"device": "gpu"}, {"device": "cuda:-1"}, {"device": "cuda:１"},
    {"grid_size": 1}, {"grid_size": True}, {"grid_size": 10000},
    {"batch_size": 0}, {"batch_size": True},
    {"timeout": 0}, {"timeout": float("nan")}, {"timeout": True},
])
def test_capacity_probe_rejects_invalid_configuration_before_spawning(kwargs, monkeypatch):
    import scripts.probe_cnn_training_capacity as script

    monkeypatch.setattr(script.subprocess, "run", lambda *a, **kw: pytest.fail("must not spawn"))
    monkeypatch.setattr(script.tempfile, "TemporaryDirectory", lambda *a, **kw: pytest.fail("must not allocate"))
    with pytest.raises(ValueError):
        probe(**kwargs)


def test_cpu_capacity_probe_measures_complete_worker_and_cleans_scratch():
    result = probe(grid_size=4)
    assert result["device"] == "cpu" and result["grid_shape"] == [2, 4, 4]
    assert result["process_peak_rss_bytes"] >= result["baseline_peak_rss_bytes"] > 0
    assert result["cuda_peak_allocated_bytes"] is None
    assert result["cuda_peak_reserved_bytes"] is None
    assert result["run_disk_sampled_peak_bytes"] >= result["run_disk_final_bytes"] > 0
    assert result["disk_samples"] > 0 and result["scratch_cleaned"]
    assert result["onnx_bytes"] > 0 and result["elapsed_seconds"] > 0
    assert set(result["metrics"]) == {"r2", "rmse", "mae", "mape", "max_error", "relative_l2"}
