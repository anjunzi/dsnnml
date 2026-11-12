from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from dsnnml.inference import EngineError, InferenceEngine
from tests.inference.test_session_switch import register


def setup(tmp_path):
    engine = InferenceEngine()
    for name, increment in (("high", 1.), ("low", 10.)):
        register(engine, tmp_path, name, increment)
    return engine, engine.create_session("high"), engine.create_session("low")


def test_two_states_advance_and_outputs_are_independent(tmp_path):
    engine, high, low = setup(tmp_path)
    first = engine.paired_step_with_identity(high, low, [0.], high_weight=.75)
    assert first.outputs.tolist() == [0.]
    second = engine.paired_step_with_identity(high, low, [0.], high_weight=.75)
    assert second.high.outputs.tolist() == [1.]
    assert second.low.outputs.tolist() == [10.]
    assert second.outputs.tolist() == [3.25]
    second.high.outputs[:] = 999
    assert engine.step(high.session_id, [0.])[0].tolist() == [2.]


@pytest.mark.parametrize("mode", ["raise", "bad_state", "mutate_feed"])
def test_second_failure_never_commits_either_state_or_stats(tmp_path, mode):
    engine, high, low = setup(tmp_path)
    original = engine._models["low"]["session"]

    def fail(names, feeds):
        if mode == "mutate_feed":
            feeds["h_0"][:] = 999
        if mode in ("raise", "mutate_feed"):
            raise RuntimeError("injected")
        return [np.zeros((1, 1), np.float32), np.full((1, 1), np.nan, np.float32)]

    engine._models["low"]["session"] = SimpleNamespace(run=fail)
    with pytest.raises(EngineError):
        engine.paired_step_with_identity(high, low, [0.], high_weight=.5)
    for ref in (high, low):
        assert engine.session_stats(ref.session_id)["count"] == 0
    engine._models["low"]["session"] = original
    result = engine.paired_step_with_identity(high, low, [0.], high_weight=.5)
    assert result.high.outputs.tolist() == result.low.outputs.tolist() == [0.]


def test_stale_binding_and_same_session_rejected(tmp_path):
    engine, high, low = setup(tmp_path)
    with pytest.raises(EngineError):
        engine.paired_step_with_identity(high, high, [0.], high_weight=.5)
    low.binding_revision += 1
    with pytest.raises(EngineError):
        engine.paired_step_with_identity(high, low, [0.], high_weight=.5)
    assert engine.session_stats(high.session_id)["count"] == 0


def test_reversed_pairs_do_not_deadlock(tmp_path):
    engine, high, low = setup(tmp_path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(engine.paired_step_with_identity, a, b, [0.], high_weight=.5)
                   for a, b in ((high, low), (low, high))]
        results = [future.result(timeout=5).outputs[0] for future in futures]
    assert sorted(results) == [0., 5.5]
    assert engine.session_stats(high.session_id)["count"] == engine.session_stats(low.session_id)["count"] == 2
