import numpy as np
import pandas as pd

from scripts.diagnose_skab_prefix_stability import prefix_halves, stability


def test_suffix_labels_are_not_parsed():
    head = pd.DataFrame(dict(datetime=range(256), anomaly=np.zeros(256))).to_csv(index=False, sep=";").encode()
    frame, halves = prefix_halves(head + b"deliberately;malformed;suffix;labels\n")
    assert len(frame) == 256 and [len(part) for part in halves] == [128, 128]


def test_first_half_threshold_is_not_fit_to_second_half():
    result = stability(np.array([1., 2., 3., 4.]), np.array([10., 11., 12., 13.]))
    assert result["later_half_at_first_threshold"]["alarm_fraction"] == 1.
    assert result["first_half_p95"] < 4.
