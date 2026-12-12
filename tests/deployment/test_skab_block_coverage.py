import numpy as np
import pandas as pd

from scripts.prepare_skab_benchmark import SENSORS
from scripts.run_skab_block_coverage import STOP, split_windows


def test_block_rows_are_disjoint_and_never_cross_a_sampling_gap():
    time = pd.date_range("2020-01-01", periods=STOP, freq="s").to_series().reset_index(drop=True)
    time.iloc[20:] += pd.Timedelta(seconds=1)
    frame = pd.DataFrame(dict(datetime=time, **{sensor: np.arange(STOP) for sensor in SENSORS}))
    values, ids = split_windows(frame)
    seen = set()
    for key in ids:
        assert len(values[key]) == len(ids[key])
        for start, end in ids[key]:
            points = set(range(start, end))
            assert not points & seen
            seen |= points
            assert time.iloc[start:end].diff().iloc[1:].eq(pd.Timedelta(seconds=1)).all()
            assert values[key].shape[1:] == (16, 8)
