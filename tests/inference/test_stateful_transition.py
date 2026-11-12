from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from dsnnml.inference import EngineConflictError, EngineError, InferenceEngine
from dsnnml.inference.stateful_transition import StatefulTransition
from tests.inference.test_session_switch import register


def setup(tmp_path):
    engine = InferenceEngine()
    refs = []
    for name, increment in (("high", 1.), ("low", 10.)):
        info = register(engine, tmp_path, name, increment)
        refs.append(dict(model_id=name, model_sha256=info.model_sha256, input_names=["x"], input_units=["1"],
                         output_names=["y"], output_units=["1"]))
    return engine, refs, dict(t_start=0., t_end=1., smoothness="c1")


def test_full_window_both_tracks_and_close(tmp_path):
    engine, refs, window = setup(tmp_path)
    with StatefulTransition(engine, *refs, window, initial_state_policy="zero") as controller:
        values = [controller.step([0.], time_value=t, expected_step=i).outputs[0]
                  for i, t in enumerate([0., .5, 1., 2.])]
        assert values == [0., 5.5, 20., 30.]
    assert not engine._sessions
    controller.close()
    with pytest.raises(EngineError, match="关闭"):
        controller.step([0.], time_value=3., expected_step=4)


def test_failed_second_side_retry_same_step(tmp_path):
    engine, refs, window = setup(tmp_path)
    with StatefulTransition(engine, *refs, window, initial_state_policy="zero") as controller:
        controller.step([0.], time_value=0., expected_step=0)
        original = engine._models["low"]["session"]

        def fail(*args):
            raise RuntimeError("injected")

        engine._models["low"]["session"] = SimpleNamespace(run=fail)
        with pytest.raises(EngineError):
            controller.step([0.], time_value=.5, expected_step=1)
        engine._models["low"]["session"] = original
        assert controller.step([0.], time_value=.5, expected_step=1).outputs[0] == 5.5
        assert controller.step([0.], time_value=.5, expected_step=1).outputs[0] == 5.5
        with pytest.raises(EngineConflictError):
            controller.step([1.], time_value=.5, expected_step=1)
        with pytest.raises(EngineError, match="时间"):
            controller.step([0.], time_value=.5, expected_step=2)
        assert controller.step([0.], time_value=1., expected_step=2).outputs[0] == 20.


def test_duplicate_concurrent_step_only_one_advances(tmp_path):
    engine, refs, window = setup(tmp_path)
    with StatefulTransition(engine, *refs, window, initial_state_policy="zero") as controller:
        def attempt():
            try:
                return controller.step([0.], time_value=0., expected_step=0)
            except EngineConflictError:
                return None
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: attempt(), range(2)))
        assert sum(r is not None for r in results) == 2
        assert controller.info()["next_step"] == 1
        assert controller.step([0.], time_value=.5, expected_step=1).outputs[0] == 5.5


def test_second_session_creation_failure_cleans_first(tmp_path, monkeypatch):
    engine, refs, window = setup(tmp_path)
    original = engine.create_session

    def create(name):
        if name == "low":
            raise EngineError("injected")
        return original(name)

    monkeypatch.setattr(engine, "create_session", create)
    with pytest.raises(EngineError):
        StatefulTransition(engine, *refs, window, initial_state_policy="zero")
    assert not engine._sessions
