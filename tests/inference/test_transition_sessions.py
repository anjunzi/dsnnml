from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from dsnnml.inference import EngineError
from dsnnml.inference.stateful_transition import TransitionSessions
from tests.inference.test_stateful_transition import setup


def test_capacity_ownership_query_and_shutdown(tmp_path):
    engine, refs, window = setup(tmp_path)
    registry = TransitionSessions(engine, max_sessions=1)
    info = registry.create(*refs, window, initial_state_policy="zero")
    identity = info["transition_id"]
    assert len(engine._sessions) == 2 and info["next_step"] == 0
    assert "session_id" not in repr(info)
    info["high"]["model_id"] = "tampered"
    assert registry.get(identity)["high"]["model_id"] == "high"
    with pytest.raises(EngineError, match="容量"):
        registry.create(*refs, window, initial_state_policy="zero")
    registry.step(identity, [0.], time_value=0., expected_step=0)
    assert registry.get(identity)["next_step"] == 1
    assert registry.get(identity)["last_time"] == 0.
    registry.close(identity)
    assert not engine._sessions
    with pytest.raises(EngineError, match="未知"):
        registry.get(identity)
    registry.create(*refs, window, initial_state_policy="zero")
    registry.shutdown()
    registry.shutdown()
    assert not engine._sessions
    with pytest.raises(EngineError, match="关闭"):
        registry.create(*refs, window, initial_state_policy="zero")


def test_close_waits_for_inflight_pair_then_releases(tmp_path):
    engine, refs, window = setup(tmp_path)
    registry = TransitionSessions(engine)
    identity = registry.create(*refs, window, initial_state_policy="zero")["transition_id"]
    entered, release, closing = Event(), Event(), Event()
    original = engine._models["low"]["session"]

    def paused(*args):
        entered.set()
        assert release.wait(5)
        return original.run(*args)

    engine._models["low"]["session"] = SimpleNamespace(run=paused)

    def close():
        closing.set()
        registry.close(identity)

    with ThreadPoolExecutor(max_workers=2) as pool:
        step = pool.submit(registry.step, identity, [0.], time_value=0., expected_step=0)
        try:
            assert entered.wait(5)
            pending = pool.submit(close)
            assert closing.wait(5) and not pending.done()
        finally:
            release.set()
        assert step.result(timeout=5).outputs.tolist() == [0.]
        pending.result(timeout=5)
    assert not engine._sessions
