import numpy as np
import pandas as pd
import pytest

from scripts.prepare_skab_benchmark import SENSORS
from scripts.verify_skab_prefix_calibration import PREFIX, aggregate_reports, partition


def frame():
    return pd.DataFrame(dict(datetime=pd.date_range("2020-01-01", periods=320, freq="s"),
        **{key: np.arange(320) for key in SENSORS}, anomaly=[0] * 288 + [1] * 32, changepoint=0))


def test_prefix_and_evaluation_never_share_source_rows():
    normal, evaluation, labels = partition(frame())
    assert normal.shape == (16, 16, 8)
    assert normal[-1, -1, 0] == PREFIX - 1
    assert evaluation[0, 0, 0] == PREFIX and labels.tolist() == [0, 0, 1, 1]


def test_anomaly_inside_prefix_is_rejected_not_trimmed():
    data = frame()
    data.loc[200, "anomaly"] = 1
    with pytest.raises(ValueError, match="do not shorten"):
        partition(data)


def test_aggregation_uses_counts_not_mean_of_experiment_rates():
    rows = [{"confusion_matrix": dict(true_positive=1, false_positive=1, true_negative=9, false_negative=1)},
            {"confusion_matrix": dict(true_positive=1, false_positive=1, true_negative=0, false_negative=0)}]
    result = aggregate_reports(rows)
    assert result["false_positive_rate"] == pytest.approx(2 / 11)
    assert result["recall"] == pytest.approx(2 / 3)
