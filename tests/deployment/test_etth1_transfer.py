from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts.verify_etth1_transfer import INPUTS, check_source, extract, infer


def test_transfer_targets_align_with_next_hour_including_window_boundary():
    dates = pd.date_range("2018-04-01", periods=49, freq="h")
    frame = pd.DataFrame(dict(date=dates, **{k: np.arange(49) for k in INPUTS}))
    raw = frame.to_csv(index=False).encode()
    x, y = extract(raw, "2018-04-01", "2018-04-03")
    assert x.shape == (2, 24, 7)
    np.testing.assert_array_equal(y, x[:, :, -1] + 1)
    assert y[0, -1] == x[1, 0, -1] and y[-1, -1] == 48
    with pytest.raises(ValueError, match="endpoint"):
        extract(frame.iloc[:-1].to_csv(index=False).encode(), "2018-04-01", "2018-04-03")
    with pytest.raises(ValueError, match="contiguous"):
        extract(frame.drop(5).to_csv(index=False).encode(), "2018-04-01", "2018-04-03")


def test_inference_resets_each_window_and_carries_only_its_own_states():
    class Step:
        def get_inputs(self):
            return [SimpleNamespace(name=k) for k in ("x_t", "h_0", "c_0")]

        def run(self, names, feed):
            assert names == ["y_t", "h_0_new", "c_0_new"]
            x = feed["x_t"][:, -1:]
            h, c = feed["h_0"], feed["c_0"]
            return x + h[0, :, :1] + c[0, :, :1], h + x[None], c + 1

    x = np.ones((2, 24, 7), dtype=np.float32)
    x[1] *= 2
    result = infer(Step(), x)
    np.testing.assert_array_equal(result[0], 1 + 2 * np.arange(24))
    np.testing.assert_array_equal(result[1], 2 + 3 * np.arange(24))
    np.testing.assert_array_equal(infer(Step(), x[1:]), result[1:])


def test_unapproved_source_never_reaches_scoring():
    with pytest.raises(ValueError, match="approved upstream"):
        check_source(b"different ETTh2 bytes")
