from datetime import datetime, timedelta

from dsnnml.service.job_manager import _beijing_now, _timestamp_sort_key


def test_job_timestamp_uses_explicit_beijing_offset():
    value = _beijing_now()
    parsed = datetime.fromisoformat(value)

    assert value.endswith("+08:00")
    assert parsed.utcoffset() == timedelta(hours=8)
    assert parsed.microsecond == 0


def test_timestamp_sort_key_compares_legacy_utc_and_beijing_by_instant():
    legacy_utc = "2026-08-12T08:51:25Z"
    beijing_same_instant = "2026-08-12T16:51:25+08:00"
    beijing_later = "2026-08-12T16:51:26+08:00"

    assert _timestamp_sort_key(legacy_utc) == _timestamp_sort_key(
        beijing_same_instant
    )
    assert _timestamp_sort_key(beijing_later) > _timestamp_sort_key(legacy_utc)
