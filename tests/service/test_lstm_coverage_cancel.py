"""Cancellation checkpoints around source authority, without training."""

import pytest

from dsnnml.service import lstm_coverage_source as source


@pytest.mark.parametrize("phase", ["initial", "numerical", "recheck"])
def test_source_cancellation_prevents_report_return(monkeypatch, tmp_path, phase):
    reads = []
    numericals = []

    class Canceled(Exception):
        pass

    def read(*args, **kwargs):
        reads.append(True)
        return {}, b"snapshot", b"data", {"dataset_sha256": "a" * 64, "snapshot_sha256": "b" * 64}

    def numerical(*args, check_cancelled):
        numericals.append(True)
        check_cancelled()
        return {}

    def check():
        if (phase == "initial" or phase == "numerical" and numericals
                or phase == "recheck" and len(reads) == 2):
            raise Canceled()

    monkeypatch.setattr(source, "read_lstm_coverage_source", read)
    monkeypatch.setattr(source, "inspect_isolated", numerical)
    with pytest.raises(Canceled):
        source.evaluate_lstm_run_coverage(None, tmp_path, "job", dataset_sha256="a" * 64,
            split="train", columns=[0], parameters={}, check_cancelled=check)
    assert len(reads) == {"initial": 0, "numerical": 1, "recheck": 2}[phase]
    assert len(numericals) == (phase != "initial")
