"""Native snapshot seam, not persistent controller or transport recovery."""

import copy

import numpy as np
import pytest

from dsnnml.inference import EngineError
from tests.inference.test_stateful_transition import setup


def test_failed_persistence_does_not_advance_either_track(tmp_path):
    engine, _, _ = setup(tmp_path)
    high, low = [engine.create_session(name) for name in ("high", "low")]
    saved = []

    def fail(snapshot, response):
        saved.append(copy.deepcopy(snapshot))
        for state in snapshot["high"]["states"].values():
            state[:] = 999
        response.outputs[:] = 999
        raise OSError("injected store failure")

    with pytest.raises(OSError, match="store failure"):
        engine.paired_step_with_identity(high, low, [0.], high_weight=.5, before_commit=fail)
    assert engine.paired_step_with_identity(high, low, [0.], high_weight=.5).outputs.tolist() == [0.]
    assert engine.paired_step_with_identity(high, low, [0.], high_weight=.5).outputs.tolist() == [5.5]
    # Independent engine registration; no old engine sessions are reused.
    restored, _, _ = setup(tmp_path)
    first, second = restored.restore_paired_sessions(saved[0])
    for state in saved[0]["low"]["states"].values():
        state[:] = 999
    assert restored.paired_step_with_identity(first, second, [0.], high_weight=.5).outputs.tolist() == [5.5]


@pytest.mark.parametrize("fault", ["hash", "missing_side", "key", "dtype", "shape", "nan"])
def test_bad_second_side_never_publishes_partial_sessions(tmp_path, fault):
    engine, _, _ = setup(tmp_path)
    high, low = [engine.create_session(name) for name in ("high", "low")]
    saved = []
    engine.paired_step_with_identity(high, low, [0.], high_weight=.5,
        before_commit=lambda snapshot, response: saved.append(snapshot))
    snapshot = saved[0]
    state_name = next(iter(snapshot["low"]["states"]))
    if fault == "hash":
        snapshot["low"]["model_sha256"] = "0" * 64
    elif fault == "missing_side":
        del snapshot["low"]
    elif fault == "key":
        del snapshot["low"]["states"][state_name]
    else:
        value = snapshot["low"]["states"][state_name]
        snapshot["low"]["states"][state_name] = {
            "dtype": value.astype(np.float64), "shape": np.zeros((999,), dtype=np.float32),
            "nan": np.full_like(value, np.nan),
        }[fault]
    before = set(engine._sessions)
    with pytest.raises(EngineError):
        engine.restore_paired_sessions(snapshot)
    assert set(engine._sessions) == before


def test_successful_store_gets_detached_state_and_response(tmp_path):
    engine, _, _ = setup(tmp_path)
    high, low = [engine.create_session(name) for name in ("high", "low")]

    def store(snapshot, response):
        for side in snapshot.values():
            for value in side["states"].values():
                value[:] = 999
        response.outputs[:] = 999
        response.high.outputs[:] = 999

    result = engine.paired_step_with_identity(high, low, [0.], high_weight=.5, before_commit=store)
    assert result.outputs.tolist() == result.high.outputs.tolist() == [0.]
    assert engine.paired_step_with_identity(high, low, [0.], high_weight=.5).outputs.tolist() == [5.5]
