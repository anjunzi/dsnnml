import pandas as pd
import pytest
import torch

from dsnnml.analysis.temporal_coverage import plan_window_rows, window_row_coverage
from dsnnml.training.parquet_data import ParquetDataConfig, make_parquet_dataset


@pytest.mark.parametrize("seq_len,stride", [(3, 1), (3, 3), (2, 5), (1, 4)])
@pytest.mark.parametrize("rows,ratios", [(40, [.5, .25, .25]), (47, [.6, .2, .2])])
def test_physical_indices_match_real_production_loader(tmp_path, seq_len, stride, rows, ratios):
    path = tmp_path / "index.parquet"
    pd.DataFrame({"input": range(rows), "output": range(rows)}).to_parquet(path, index=False)
    config = ParquetDataConfig(str(path), seq_len=seq_len, stride=stride, input_variables=["input"],
                               output_variables=["output"], train_ratio=ratios[0], val_ratio=ratios[1], test_ratio=ratios[2])
    datasets = make_parquet_dataset(config)
    all_indices = []
    for split, (inputs, _) in zip(("train", "validation", "test"), datasets):
        plan = plan_window_rows(rows, seq_len=seq_len, stride=stride, ratios=ratios, split=split)
        actual = sorted(set(int(v) for v in inputs.flatten().tolist()))
        assert plan["row_indices"] == actual
        assert plan["window_count"] == len(inputs)
        assert plan["window_step_count"] == inputs.numel()
        assert plan["selected_row_count"] == len(actual)
        assert plan["omitted_segment_rows"] == plan["segment_stop"] - plan["segment_start"] - len(actual)
        assert not set(actual) & set(all_indices)
        all_indices.extend(actual)


def test_gaps_and_tails_do_not_create_fake_boundary_coverage():
    values = torch.zeros(40, 1)
    values[[2, 19]] = 1  # Training stride gaps and unused tail, not used by any window.
    kwargs = dict(seq_len=2, stride=5, ratios=[.5, .25, .25], split="train",
                  parameters=dict(bounds=[[0, 1]], input_names=["x"], input_units=["1"], n_bins=2))
    result = window_row_coverage(values, **kwargs)
    assert result["selection"]["row_intervals"] == [[0, 2], [5, 7], [10, 12], [15, 17]]
    assert result["selection"]["omitted_segment_rows"] == 12
    assert result["coverage"]["report"]["boundary_coverage"] == .5
    assert result["coverage"]["submitted_rows"] == 8
    assert not result["run_binding_verified"] and not result["training_performed"]


@pytest.mark.parametrize("change", [dict(row_count=True), dict(seq_len=0), dict(stride=False),
                                   dict(ratios=[.5, .5, 0]), dict(ratios=[.5, .2, .2]),
                                   dict(ratios=[float("nan"), .2, .2]), dict(split="all"), dict(seq_len=11)])
def test_invalid_plan_rejected(change):
    value = dict(row_count=40, seq_len=2, stride=1, ratios=[.5, .25, .25], split="train")
    value.update(change)
    with pytest.raises(ValueError):
        plan_window_rows(**value)


def test_internal_values_and_selected_budget_are_guarded():
    kwargs = dict(seq_len=2, stride=1, ratios=[.5, .25, .25], split="train",
                  parameters=dict(bounds=[[0, 1]], input_names=["x"], input_units=["1"]))
    for values in (torch.zeros(40, 1, dtype=torch.float64), torch.full((40, 1), float("nan")), torch.zeros(40)):
        with pytest.raises(ValueError):
            window_row_coverage(values, **kwargs)
    with pytest.raises(ValueError, match="4096"):
        window_row_coverage(torch.zeros(10000, 1), **kwargs)
