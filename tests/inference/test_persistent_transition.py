"""Owned controller recovery with actual temporary storage and synthetic ONNX."""

import pytest

from dsnnml.inference import EngineConflictError, EngineError
from dsnnml.inference.stateful_transition import TransitionSessions
from dsnnml.inference.transition_store import TransitionCheckpointStore
from tests.inference.test_stateful_transition import setup


def test_reopen_zero_and_committed_pair_replays_then_advances(tmp_path):
    engine, refs, window = setup(tmp_path)
    store = TransitionCheckpointStore(tmp_path / "records")
    registry = TransitionSessions(engine, checkpoint_store=store)
    identity = registry.create(*refs, window, initial_state_policy="zero")["transition_id"]
    registry.shutdown()
    assert not engine._sessions and store.read(identity)["status"] == "active"
    registry = TransitionSessions(engine, checkpoint_store=store)
    assert registry.get(identity)["next_step"] == 0
    result = registry.step(identity, [0.], time_value=0., expected_step=0)
    registry.shutdown()
    restored_engine, _, _ = setup(tmp_path)
    restored = TransitionSessions(restored_engine, checkpoint_store=TransitionCheckpointStore(tmp_path / "records"))
    replay = restored.step(identity, [0.], time_value=0., expected_step=0)
    assert replay.outputs.tolist() == result.outputs.tolist()
    assert replay.high.latency_us == result.high.latency_us
    assert restored.get(identity)["next_step"] == 1
    assert restored.step(identity, [0.], time_value=.5, expected_step=1).outputs.tolist() == [5.5]
    restored.close(identity)
    assert store.read(identity)["status"] == "closed"
    restored.shutdown()
    empty = TransitionSessions(restored_engine, checkpoint_store=store)
    with pytest.raises(EngineError, match="未知"):
        empty.get(identity)
    empty.shutdown()
    assert not restored_engine._sessions


def test_old_owner_is_fenced_for_query_replay_and_advance(tmp_path):
    engine, refs, window = setup(tmp_path)
    store = TransitionCheckpointStore(tmp_path / "records")
    old = TransitionSessions(engine, checkpoint_store=store)
    identity = old.create(*refs, window, initial_state_policy="zero")["transition_id"]
    old.step(identity, [0.], time_value=0., expected_step=0)
    fresh_engine, _, _ = setup(tmp_path)
    new = TransitionSessions(fresh_engine, checkpoint_store=store)
    try:
        with pytest.raises(EngineConflictError):
            old.get(identity)
        for step, time in ((0, 0.), (1, .5)):
            with pytest.raises(EngineConflictError):
                old.step(identity, [0.], time_value=time, expected_step=step)
        with pytest.raises(EngineConflictError):
            old.close(identity)
        assert new.step(identity, [0.], time_value=.5, expected_step=1).outputs.tolist() == [5.5]
        old.shutdown()  # A stale owner's shutdown must not close the new record.
        assert store.read(identity)["status"] == "active"
    finally:
        old.shutdown()
        new.shutdown()


@pytest.mark.parametrize("committed", [False, True])
def test_store_failure_fences_local_state_and_restores_committed_prefix(tmp_path, monkeypatch, committed):
    engine, refs, window = setup(tmp_path)
    store = TransitionCheckpointStore(tmp_path / "records")
    registry = TransitionSessions(engine, checkpoint_store=store)
    identity = registry.create(*refs, window, initial_state_policy="zero")["transition_id"]
    registry.step(identity, [0.], time_value=0., expected_step=0)
    before = store.read(identity)
    original_save = store.save
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            if committed:
                original_save(*args, **kwargs)
            raise OSError("injected save failure")
        patch.setattr(store, "save", fail)
        with pytest.raises(EngineError, match="恢复"):
            registry.step(identity, [0.], time_value=.5, expected_step=1)
    if committed:
        assert store.read(identity)["payload"]["next_step"] == 2
    else:
        assert store.read(identity) == before
    with pytest.raises(EngineConflictError):
        registry.step(identity, [0.], time_value=.5, expected_step=1)
    registry.shutdown()
    recovered = TransitionSessions(engine, checkpoint_store=store)
    assert recovered.get(identity)["next_step"] == (2 if committed else 1)
    assert recovered.step(identity, [0.], time_value=.5, expected_step=1).outputs.tolist() == [5.5]
    assert recovered.get(identity)["next_step"] == 2
    assert recovered.step(identity, [0.], time_value=1., expected_step=2).outputs.tolist() == [20.]
    recovered.shutdown()


def test_create_storage_failure_leaves_no_sessions(tmp_path, monkeypatch):
    engine, refs, window = setup(tmp_path)
    store = TransitionCheckpointStore(tmp_path / "records")
    registry = TransitionSessions(engine, checkpoint_store=store)
    def fail(*args, **kwargs):
        raise OSError("injected initial save failure")
    monkeypatch.setattr(store, "save", fail)
    with pytest.raises(EngineError):
        registry.create(*refs, window, initial_state_policy="zero")
    assert store.active_ids() == [] and not engine._sessions
    registry.shutdown()
