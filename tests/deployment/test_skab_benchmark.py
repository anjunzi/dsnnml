import numpy as np
import pandas as pd
import pytest

from scripts.prepare_skab_benchmark import SENSORS, SEQ, windows


def frame():
    times = list(pd.date_range("2020-01-01", periods=SEQ, freq="s"))
    times += list(pd.date_range("2020-01-02", periods=SEQ, freq="s"))
    return pd.DataFrame(dict(datetime=times, **{key: np.arange(SEQ * 2) for key in SENSORS}))


def test_windows_do_not_cross_gap_and_aggregate_anomaly_not_changepoint():
    series = frame()
    series["anomaly"] = [0] * (SEQ * 2 - 1) + [1]
    series["changepoint"] = [1] + [0] * (SEQ * 2 - 1)
    x, y = windows(series, True)
    assert x.shape == (2, SEQ, len(SENSORS))
    assert y.tolist() == [0, 1]
    assert x[:, 0, 0].tolist() == [0, SEQ]


def test_normal_rejects_label_columns_and_nonincreasing_timestamp():
    series = frame()
    series["anomaly"] = 0
    with pytest.raises(ValueError, match="columns"):
        windows(series, False)
    series = series.drop(columns="anomaly")
    series.loc[1, "datetime"] = series.loc[0, "datetime"]
    with pytest.raises(ValueError, match="increase"):
        windows(series, False)
