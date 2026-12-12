import pytest

from scripts.audit_skab_coverage import check_rows


def test_adjacent_rows_are_disjoint_not_independent_experiments():
    result = check_rows(dict(train=[[0, 16]], calibration=[[16, 32]], validation=[[32, 48]]), 48)
    assert result["validation"] == dict(windows=1, covered_source_rows=16)


@pytest.mark.parametrize("partitions", [dict(train=[[0, 16]], validation=[[8, 24]]),
    dict(train=[[0, 16], [0, 16]])])
def test_overlap_rejected_including_within_partition(partitions):
    with pytest.raises(ValueError, match="overlapping"):
        check_rows(partitions, 48)


@pytest.mark.parametrize("interval", [[-1, 15], [0, 17], [40, 56]])
def test_invalid_source_window_rejected(interval):
    with pytest.raises(ValueError, match="invalid"):
        check_rows(dict(train=[interval]), 48)
