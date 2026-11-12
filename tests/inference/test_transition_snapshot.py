"""Bounded snapshot codec against registered synthetic ONNX models."""

import base64
import copy

import numpy as np
import pytest

from dsnnml.inference import EngineError
from dsnnml.inference.transition_snapshot import (
    decode_transition_snapshot,
    encode_transition_snapshot,
)
from dsnnml.inference.transition_store import TransitionCheckpointStore
from tests.inference.test_stateful_transition import setup


def captured(tmp_path):
    engine, refs, window = setup(tmp_path)
    references = dict(high=refs[0], low=refs[1], window=window, initial_state_policy="zero")
    high, low = [engine.create_session(name) for name in ("high", "low")]
    engine.paired_step_with_identity(high, low, [0.], high_weight=1.)
    saved = []

    def save(states, response):
        saved.append(encode_transition_snapshot(engine, references, states, next_step=2, last_time=.5,
            last_response=((1, .5, np.array([0.], dtype=np.float32).tobytes()), response)))

    engine.paired_step_with_identity(high, low, [0.], high_weight=.5, before_commit=save)
    return engine, saved[0]


def test_codec_store_reopen_and_native_restore(tmp_path):
    engine, record = captured(tmp_path)
    store = TransitionCheckpointStore(tmp_path / "store")
    store.save("a" * 32, record)
    loaded = TransitionCheckpointStore(tmp_path / "store").read("a" * 32)["payload"]
    decoded = decode_transition_snapshot(engine, loaded)
    assert decoded["next_step"] == 2 and decoded["last_time"] == .5
    key, response = decoded["last_response"]
    assert key[:2] == (1, .5) and response.outputs.tolist() == [5.5]
    assert encode_transition_snapshot(engine, decoded["references"], decoded["states"],
        next_step=2, last_time=.5, last_response=decoded["last_response"]) == record
    # The codec does not replace ONNX shape checks or publish sessions itself.
    fresh, _, _ = setup(tmp_path)
    high, low = fresh.restore_paired_sessions(decoded["states"])
    assert fresh.paired_step_with_identity(high, low, [0.], high_weight=0.).outputs.tolist() == [20.]


@pytest.mark.parametrize("fault", ["version", "step", "time", "response_step", "response_time",
                                  "identity", "revision", "mixed", "huge_shape", "base64", "nan"])
def test_snapshot_mismatch_rejected_without_session_mutation(tmp_path, fault):
    engine, original = captured(tmp_path)
    record = copy.deepcopy(original)
    state = next(iter(record["states"]["low"]["states"].values()))
    if fault == "version":
        record["schema_version"] = True
    elif fault == "step":
        record["next_step"] = 2049
    elif fault == "time":
        record["last_time"] = float("nan")
    elif fault == "response_step":
        record["last_response"]["step"] = 0
    elif fault == "response_time":
        record["last_response"]["time"] = .1
    elif fault == "identity":
        record["states"]["low"]["model_sha256"] = "0" * 64
    elif fault == "revision":
        record["last_response"]["low"]["binding_revision"] = 2
    elif fault == "mixed":
        record["last_response"]["outputs"]["data"] = base64.b64encode(np.array([999.], dtype="<f8").tobytes()).decode()
    elif fault == "huge_shape":
        state["shape"] = [2 * 1024 * 1024] * 8
    elif fault == "base64":
        state["data"] = "!" * len(state["data"])
    else:
        state["data"] = base64.b64encode(np.array([float("nan")], dtype="<f4").tobytes()).decode()
    sessions = set(engine._sessions)
    with pytest.raises((EngineError, ValueError)):
        decode_transition_snapshot(engine, record)
    assert set(engine._sessions) == sessions
