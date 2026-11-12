"""Explicit CPU session version transitions, not training or deployment."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from dsnnml.inference import EngineConflictError, EngineError, InferenceEngine


def register(engine, directory, name, increment, width=1, stateful=True):
    def tensor(key):
        return helper.make_tensor_value_info(key, TensorProto.FLOAT, [1, width])
    nodes = [helper.make_node("Add", ["x", "h_0" if stateful else "increment"], ["y"])]
    if stateful:
        nodes.append(helper.make_node("Add", ["h_0", "increment"], ["h_0_new"]))
    graph = helper.make_graph(nodes, name,
        [tensor(key) for key in (["x", "h_0"] if stateful else ["x"])],
        [tensor(key) for key in (["y", "h_0_new"] if stateful else ["y"])],
        [helper.make_tensor("increment", TensorProto.FLOAT, [width], [increment] * width)])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path = directory / (name + ".onnx")
    onnx.save(model, str(path))
    return engine.register_model(name, str(path))


def switch(engine, session, target, **changes):
    arguments = dict(expected_revision=session.binding_revision,
                     expected_model_sha256=session.model_sha256,
                     target_model_sha256=target.model_sha256, state_policy="reset")
    arguments.update(changes)
    return engine.switch_session(session.session_id, target.model_id, **arguments)


def rollback(engine, info, **changes):
    arguments = dict(expected_revision=info.binding_revision,
                     expected_model_sha256=info.model_sha256, state_policy="restore_snapshot")
    arguments.update(changes)
    return engine.rollback_session(info.session_id, **arguments)


def test_reset_switch_and_snapshot_rollback(tmp_path):
    engine = InferenceEngine()
    old = register(engine, tmp_path, "v1", 1)
    new = register(engine, tmp_path, "v2", 10)
    session = engine.create_session(old.model_id)
    other = engine.create_session(old.model_id)
    assert engine.step(session.session_id, [0])[0] == [0]
    assert engine.step(session.session_id, [0])[0] == [1]
    changed = switch(engine, session, new)
    assert changed.binding_revision == 2
    assert changed.rollback_model_id == old.model_id
    assert changed.rollback_model_sha256 == old.model_sha256
    assert engine.session_stats(session.session_id)["count"] == 0
    assert engine.step(session.session_id, [0])[0] == [0]
    assert engine.step(session.session_id, [0])[0] == [10]
    assert engine.step(other.session_id, [0])[0] == [0]
    restored = rollback(engine, changed)
    assert restored.model_id == old.model_id and restored.binding_revision == 3
    assert restored.rollback_model_id == ""
    assert engine.session_stats(session.session_id)["count"] == 0
    assert engine.step(session.session_id, [0])[0] == [2]  # before-switch state, not zero or new state
    with pytest.raises(EngineConflictError):
        rollback(engine, restored)
    with pytest.raises(EngineConflictError):
        switch(engine, session, new)  # ABA: same model bytes, stale revision
    restored.model_id = "forged"
    assert engine.session_info(session.session_id).model_id == "v1"


@pytest.mark.parametrize("change", [
    {"expected_revision": 0}, {"expected_revision": True}, {"expected_revision": 2},
    {"expected_model_sha256": "wrong"}, {"target_model_sha256": "wrong"},
    {"state_policy": "inherit"},
])
def test_invalid_switch_is_nonmutating(tmp_path, change):
    engine = InferenceEngine()
    old = register(engine, tmp_path, "v1", 1)
    new = register(engine, tmp_path, "v2", 10)
    session = engine.create_session(old.model_id)
    engine.step(session.session_id, [0])
    with pytest.raises(EngineError):
        switch(engine, session, new, **change)
    assert engine.session_info(session.session_id) == session
    assert engine.session_stats(session.session_id)["count"] == 1
    assert engine.step(session.session_id, [0])[0] == [1]


@pytest.mark.parametrize("width,stateful", [(2, True), (1, False)])
def test_incompatible_data_contract(tmp_path, width, stateful):
    engine = InferenceEngine()
    old = register(engine, tmp_path, "v1", 1)
    new = register(engine, tmp_path, "v2", 10, width, stateful)
    session = engine.create_session(old.model_id)
    with pytest.raises(EngineError, match="相同"):
        switch(engine, session, new)
    assert engine.session_info(session.session_id) == session


def test_competing_switches_only_one_revision_wins(tmp_path):
    engine = InferenceEngine()
    old = register(engine, tmp_path, "v1", 1)
    targets = [register(engine, tmp_path, "v" + str(i), i) for i in (2, 3)]
    session = engine.create_session(old.model_id)
    barrier = Barrier(2)
    def attempt(target):
        barrier.wait(timeout=10)
        try:
            return switch(engine, session, target)
        except EngineConflictError:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, targets))
    winner = [item for item in results if item is not None]
    assert len(winner) == 1
    assert engine.session_info(session.session_id) == winner[0]


def test_switch_waits_for_step_and_snapshots_completed_state(tmp_path):
    engine = InferenceEngine()
    old = register(engine, tmp_path, "v1", 1)
    new = register(engine, tmp_path, "v2", 10)
    session = engine.create_session(old.model_id)
    entered, release, switching = Event(), Event(), Event()
    original = engine._models[old.model_id]["session"]
    def paused(names, feeds):
        entered.set()
        assert release.wait(timeout=10)
        return original.run(names, feeds)
    engine._models[old.model_id]["session"] = SimpleNamespace(run=paused)
    def transition():
        switching.set()
        return switch(engine, session, new)
    with ThreadPoolExecutor(max_workers=2) as pool:
        step = pool.submit(engine.step, session.session_id, [0])
        try:
            assert entered.wait(timeout=10)
            change = pool.submit(transition)
            assert switching.wait(timeout=10)
            assert not change.done()
        finally:
            release.set()
        np.testing.assert_array_equal(step.result(timeout=10)[0], [0])
        changed = change.result(timeout=10)
    engine._models[old.model_id]["session"] = original
    rollback(engine, changed)
    assert engine.step(session.session_id, [0])[0] == [1]


def test_one_level_snapshot_and_close(tmp_path, monkeypatch):
    engine = InferenceEngine()
    versions = [register(engine, tmp_path, "v" + str(i), i) for i in (1, 2, 3)]
    session = engine.create_session("v1")
    with pytest.raises(EngineError):
        switch(engine, session, versions[0])
    changed = switch(engine, session, versions[1])
    changed = switch(engine, changed, versions[2])
    with pytest.raises(EngineError):
        rollback(engine, changed, state_policy="reset")
    restored = rollback(engine, changed)
    assert restored.model_id == "v2"
    with pytest.raises(EngineConflictError):
        rollback(engine, restored)
    captured = engine._get_session(session.session_id)
    engine.close_session(session.session_id)
    # A concurrent caller that obtained the object before close must still fail.
    monkeypatch.setattr(engine, "_get_session", lambda _: captured)
    for operation in [lambda: engine.step(session.session_id, [0]),
                      lambda: engine.session_info(session.session_id),
                      lambda: engine.reset_session(session.session_id),
                      lambda: switch(engine, restored, versions[2])]:
        with pytest.raises(EngineError, match="关闭"):
            operation()


@pytest.fixture
def grpc_switch(tmp_path):
    import grpc

    from dsnnml.inference import inference_pb2_grpc
    from dsnnml.inference.grpc_server import create_server

    engine = InferenceEngine()
    versions = [register(engine, tmp_path, "v" + str(i), i) for i in (1, 10)]
    server = create_server(engine, port=0, host="127.0.0.1")
    server.start()
    channel = grpc.insecure_channel("127.0.0.1:" + str(server._port))
    try:
        grpc.channel_ready_future(channel).result(timeout=10)
        yield inference_pb2_grpc.InferenceServiceStub(channel), versions
    finally:
        channel.close()
        server.stop(grace=None).wait(timeout=10)


def test_grpc_switch_rollback_and_conflict_codes(grpc_switch):
    import grpc

    from dsnnml.inference import inference_pb2 as pb

    stub, (old, new) = grpc_switch
    session = stub.CreateSession(pb.CreateSessionRequest(model_id=old.model_id), timeout=10)
    ref = pb.SessionRef(session_id=session.session_id)
    assert stub.GetSession(ref, timeout=10) == session
    assert session.binding_revision == 1 and session.rollback_model_id == ""
    step = pb.StepRequest(session_id=session.session_id, inputs=[0])
    assert list(stub.Step(step, timeout=10).outputs) == [0]
    request = pb.SwitchSessionRequest(session_id=session.session_id,
        target_model_id=new.model_id, expected_revision=session.binding_revision,
        expected_model_sha256=session.model_sha256, target_model_sha256=new.model_sha256,
        state_policy="reset")
    changed = stub.SwitchSession(request, timeout=10)
    assert changed == stub.GetSession(ref, timeout=10)
    assert changed.binding_revision == 2 and changed.model_id == new.model_id
    assert changed.rollback_model_id == old.model_id
    assert changed.rollback_model_sha256 == old.model_sha256
    assert list(stub.Step(step, timeout=10).outputs) == [0]
    assert list(stub.Step(step, timeout=10).outputs) == [10]
    assert stub.ResetSession(ref, timeout=10) == changed
    with pytest.raises(grpc.RpcError) as exc:
        stub.SwitchSession(request, timeout=10)
    assert exc.value.code() == grpc.StatusCode.FAILED_PRECONDITION
    back = pb.RollbackSessionRequest(session_id=session.session_id,
        expected_revision=changed.binding_revision, expected_model_sha256=changed.model_sha256,
        state_policy="restore_snapshot")
    restored = stub.RollbackSession(back, timeout=10)
    assert restored.model_id == old.model_id and restored.binding_revision == 3
    assert restored.rollback_model_id == restored.rollback_model_sha256 == ""
    assert list(stub.Step(step, timeout=10).outputs) == [1]
    with pytest.raises(grpc.RpcError) as exc:
        stub.RollbackSession(back, timeout=10)
    assert exc.value.code() == grpc.StatusCode.FAILED_PRECONDITION
    assert stub.CloseSession(ref, timeout=10).ok
    with pytest.raises(grpc.RpcError) as exc:
        stub.GetSession(ref, timeout=10)
    assert exc.value.code() == grpc.StatusCode.NOT_FOUND


@pytest.mark.parametrize("field,value,code", [
    ("state_policy", "", "INVALID_ARGUMENT"),
    ("expected_revision", 0, "INVALID_ARGUMENT"),
    ("target_model_sha256", "wrong", "FAILED_PRECONDITION"),
    ("expected_model_sha256", "wrong", "FAILED_PRECONDITION"),
    ("target_model_id", "missing", "NOT_FOUND"),
])
def test_grpc_refused_switch_does_not_modify_session(grpc_switch, field, value, code):
    import grpc

    from dsnnml.inference import inference_pb2 as pb

    stub, (old, new) = grpc_switch
    session = stub.CreateSession(pb.CreateSessionRequest(model_id=old.model_id), timeout=10)
    request = pb.SwitchSessionRequest(session_id=session.session_id,
        target_model_id=new.model_id, expected_revision=session.binding_revision,
        expected_model_sha256=session.model_sha256, target_model_sha256=new.model_sha256,
        state_policy="reset")
    setattr(request, field, value)
    with pytest.raises(grpc.RpcError) as exc:
        stub.SwitchSession(request, timeout=10)
    assert exc.value.code() == getattr(grpc.StatusCode, code)
    assert stub.GetSession(pb.SessionRef(session_id=session.session_id), timeout=10) == session


@pytest.mark.parametrize("arguments", [
    {"expected_revision": 1}, {"expected_model_sha256": "only"},
    {"expected_revision": 0, "expected_model_sha256": "bad"},
    {"expected_revision": True, "expected_model_sha256": "bad"},
    {"expected_revision": 2, "expected_model_sha256": "bad"},
])
def test_sdk_pinned_step_refusal_is_nonmutating(tmp_path, arguments):
    engine = InferenceEngine()
    register(engine, tmp_path, "v1", 1)
    session = engine.create_session("v1")
    with pytest.raises(EngineError):
        engine.step_with_identity(session.session_id, [0], **arguments)
    assert engine.session_stats(session.session_id)["count"] == 0
    result = engine.step_with_identity(session.session_id, [0],
        expected_revision=session.binding_revision, expected_model_sha256=session.model_sha256)
    assert result.model_id == "v1" and result.binding_revision == 1
    assert result.model_sha256 == session.model_sha256
    np.testing.assert_array_equal(result.outputs, [0])


def test_grpc_step_identity_survives_switch_before_response(grpc_switch, monkeypatch):
    import grpc

    from dsnnml.inference import inference_pb2 as pb

    stub, (old, new) = grpc_switch
    session = stub.CreateSession(pb.CreateSessionRequest(model_id=old.model_id), timeout=10)
    ref = pb.SessionRef(session_id=session.session_id)
    original = InferenceEngine.step_with_identity

    def after_execution(engine, *args, **kwargs):
        result = original(engine, *args, **kwargs)
        switch(engine, session, new)
        return result  # gRPC assembles the reply only after the binding has changed.

    monkeypatch.setattr(InferenceEngine, "step_with_identity", after_execution)
    request = pb.StepRequest(session_id=session.session_id, inputs=[0],
        expected_revision=session.binding_revision, expected_model_sha256=session.model_sha256)
    result = stub.Step(request, timeout=10)
    current = stub.GetSession(ref, timeout=10)
    assert result.model_id == old.model_id and result.binding_revision == 1
    assert result.model_sha256 == old.model_sha256
    assert current.model_id == new.model_id and current.binding_revision == 2
    monkeypatch.setattr(InferenceEngine, "step_with_identity", original)
    with pytest.raises(grpc.RpcError) as exc:
        stub.Step(request, timeout=10)
    assert exc.value.code() == grpc.StatusCode.FAILED_PRECONDITION
    assert stub.GetStats(ref, timeout=10).count == 0
    # Omitting both guards is supported, but actual execution identity is always returned.
    latest = stub.Step(pb.StepRequest(session_id=session.session_id, inputs=[0]), timeout=10)
    assert list(latest.outputs) == [0]
    assert latest.model_id == new.model_id and latest.binding_revision == 2
    assert latest.model_sha256 == new.model_sha256


@pytest.mark.parametrize("fields,code", [
    ({"expected_revision": 1}, "INVALID_ARGUMENT"),
    ({"expected_model_sha256": "only"}, "INVALID_ARGUMENT"),
    ({"expected_revision": 0, "expected_model_sha256": "bad"}, "INVALID_ARGUMENT"),
    ({"expected_revision": 1, "expected_model_sha256": ""}, "FAILED_PRECONDITION"),
])
def test_grpc_step_guard_presence(grpc_switch, fields, code):
    import grpc

    from dsnnml.inference import inference_pb2 as pb

    stub, (old, _) = grpc_switch
    session = stub.CreateSession(pb.CreateSessionRequest(model_id=old.model_id), timeout=10)
    request = pb.StepRequest(session_id=session.session_id, inputs=[0], **fields)
    with pytest.raises(grpc.RpcError) as exc:
        stub.Step(request, timeout=10)
    assert exc.value.code() == getattr(grpc.StatusCode, code)
    assert stub.GetStats(pb.SessionRef(session_id=session.session_id), timeout=10).count == 0
