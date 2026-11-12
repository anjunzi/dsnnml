"""Tiny CPU ONNX registration snapshots; no optimizer or training."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from dsnnml.inference import EngineError, InferenceEngine


def model(path, bias):
    graph = helper.make_graph([helper.make_node("Add", ["x", "bias"], ["y"])], "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 1])],
        [helper.make_tensor("bias", TensorProto.FLOAT, [1], [bias])])
    value = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    value.ir_version = 8
    onnx.save(value, str(path))
    return path


def test_identity_idempotency_and_session_isolation(tmp_path):
    old, new = model(tmp_path / "old.onnx", 1), model(tmp_path / "new.onnx", 2)
    engine = InferenceEngine()
    first = engine.register_model("v1", str(old))
    assert first.model_sha256 == hashlib.sha256(old.read_bytes()).hexdigest()
    session = engine.create_session("v1")
    assert session.model_sha256 == first.model_sha256
    assert engine.register_model("v1", str(old)) == first
    with pytest.raises(EngineError, match="覆盖"):
        engine.register_model("v1", str(new))
    engine.register_model("v2", str(new))
    # Returned metadata must not mutate private version or session identity.
    first.model_sha256 = "forged"
    engine.list_models()[0].state_names.append("forged")
    session.model_id = "v2"
    session.input_dim = 20
    np.testing.assert_array_equal(engine.step(session.session_id, np.array([0]))[0], [1])
    reset = engine.reset_session(session.session_id)
    reset.model_id = "v2"
    assert engine.reset_session(session.session_id).model_id == "v1"
    assert engine.list_models()[0].state_names == []
    np.testing.assert_array_equal(engine.predict("v2", [[0]])[0], [[2]])


def test_source_changed_after_snapshot_does_not_change_loaded_identity(tmp_path, monkeypatch):
    path = model(tmp_path / "model.onnx", 1)
    replacement = model(tmp_path / "replacement.onnx", 9).read_bytes()
    original = path.read_bytes()
    engine = InferenceEngine()
    create = engine._ort.InferenceSession
    def intercept(source, **kwargs):
        assert source == original
        path.write_bytes(replacement)
        return create(source, **kwargs)
    monkeypatch.setattr(engine._ort, "InferenceSession", intercept)
    info = engine.register_model("v1", str(path))
    assert info.model_sha256 == hashlib.sha256(original).hexdigest()
    np.testing.assert_array_equal(engine.predict("v1", [[0]])[0], [[1]])


def test_concurrent_distinct_versions_cannot_overwrite(tmp_path, monkeypatch):
    paths = [model(tmp_path / (str(i) + ".onnx"), i) for i in (1, 2)]
    engine = InferenceEngine()
    barrier = Barrier(2)
    create = engine._ort.InferenceSession
    def synchronized(source, **kwargs):
        session = create(source, **kwargs)
        barrier.wait(timeout=20)
        return session
    monkeypatch.setattr(engine._ort, "InferenceSession", synchronized)
    def register(path):
        try:
            return engine.register_model("fixed", str(path)).model_sha256
        except EngineError:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(register, paths))
    assert sum(value is not None for value in results) == 1
    assert engine.list_models()[0].model_sha256 == next(value for value in results if value)


@pytest.mark.parametrize("bad", ["", " padded ", 1, "a" * 129])
def test_invalid_ids(bad, tmp_path):
    with pytest.raises(EngineError):
        InferenceEngine().register_model(bad, str(tmp_path / "missing"))
