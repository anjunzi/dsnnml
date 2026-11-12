"""Latest response replay is in-memory, input-bound and mutation isolated."""

import pytest

from dsnnml.inference import EngineConflictError
from dsnnml.inference.engine import EngineCanceledError
from dsnnml.inference.stateful_transition import StatefulTransition
from tests.inference.test_stateful_transition import setup


def test_response_copy_and_no_engine_call_on_replay(tmp_path, monkeypatch):
    engine, refs, window = setup(tmp_path)
    with StatefulTransition(engine, *refs, window, initial_state_policy="zero") as pair:
        response = pair.step([0.], time_value=0., expected_step=0)
        latency = response.high.latency_us
        response.outputs[:] = 999
        response.high.outputs[:] = 999
        with monkeypatch.context() as patch:
            def forbidden(*args, **kwargs):
                pytest.fail("replay must not execute either model")
            patch.setattr(engine, "paired_step_with_identity", forbidden)
            replay = pair.step([[0.]], time_value=0., expected_step=0)
            assert replay.outputs.tolist() == replay.high.outputs.tolist() == [0.]
            assert replay.high.latency_us == latency
            replay.low.outputs[:] = 777
            assert pair.step([0.], time_value=0., expected_step=0).low.outputs.tolist() == [0.]
            for inputs, time in (([1.], 0.), ([0.], .1)):
                with pytest.raises(EngineConflictError):
                    pair.step(inputs, time_value=time, expected_step=0)
            def canceled():
                raise EngineCanceledError("canceled replay")
            with pytest.raises(EngineCanceledError):
                pair.step([0.], time_value=0., expected_step=0, check_cancelled=canceled)
        assert pair.info()["next_step"] == 1
        assert pair.step([0.], time_value=.5, expected_step=1).outputs.tolist() == [5.5]
        with pytest.raises(EngineConflictError):
            pair.step([0.], time_value=0., expected_step=0)
        assert pair.info()["next_step"] == 2
