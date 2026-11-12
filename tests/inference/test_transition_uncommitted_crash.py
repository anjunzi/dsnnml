"""A real SQLite write interrupted before commit, observed through gRPC only."""

import hashlib
import json
import multiprocessing
import sqlite3
from pathlib import Path
from threading import Event

import grpc
import pytest

from dsnnml.inference import InferenceEngine
from dsnnml.inference import inference_pb2 as pb
from dsnnml.inference import inference_pb2_grpc as rpc
from dsnnml.inference.grpc_server import create_server
from tests.inference.test_registry_grpc_restart import running
from tests.inference.test_session_switch import register


def _serve_before_commit(models, transitions, signal):
    engine = InferenceEngine(registry_dir=models)
    original_connect = sqlite3.connect
    database = str(Path(transitions) / "transitions.sqlite3")

    class PausedConnection(sqlite3.Connection):
        def execute(self, sql, parameters=()):
            cursor = super().execute(sql, parameters)
            # Only the external SQLite adapter is instrumented. The INSERT has
            # really executed in the production store's still-open transaction.
            if sql.startswith("INSERT OR REPLACE INTO transitions "):
                payload = json.loads(parameters[4])
                if payload.get("next_step") == 2:
                    signal.send(("write_uncommitted", parameters[0], self.in_transaction))
                    if not Event().wait(30):
                        raise RuntimeError("test parent did not stop the uncommitted child")
            return cursor

    def connect(path, *args, **kwargs):
        if str(path) == database:
            kwargs["factory"] = PausedConnection
        return original_connect(path, *args, **kwargs)

    sqlite3.connect = connect
    server = create_server(engine, host="127.0.0.1", port=0, transition_dir=transitions)
    server.start()
    try:
        signal.send(("ready", server._port))
        signal.recv()
    finally:
        server.stop(0).wait(5)
        sqlite3.connect = original_connect
        signal.close()


def _model_bytes(root):
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


def test_uncommitted_step_exit_restores_prefix_and_retries_once(tmp_path):
    models, transitions = tmp_path / "models", tmp_path / "transitions"
    engine = InferenceEngine(registry_dir=models)
    refs = []
    for name, increment in (("high", 1.), ("low", 10.)):
        info = register(engine, tmp_path, name, increment)
        refs.append(dict(model_id=name, model_sha256=info.model_sha256, input_names=["x"],
                         input_units=["1"], output_names=["y"], output_units=["1"]))
    original_models = _model_bytes(models)
    original_sources = {name: (tmp_path / (name + ".onnx")).read_bytes() for name in ("high", "low")}
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_serve_before_commit, args=(str(models), str(transitions), child))
    process.start()
    child.close()
    channel = None
    try:
        assert parent.poll(20), "owned server did not become ready"
        kind, port = parent.recv()
        assert kind == "ready"
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        stub = rpc.InferenceServiceStub(channel)
        created = stub.CreateTransition(pb.CreateTransitionRequest(high=refs[0], low=refs[1],
            window=dict(t_start=0., t_end=1., smoothness="c1"), initial_state_policy="zero"), timeout=5)
        identity = created.transition_id
        committed = pb.TransitionStepRequest(transition_id=identity, inputs=[0.],
                                             expected_step=0, time_value=0.)
        first = stub.StepTransition(committed, timeout=5)
        assert list(first.outputs) == [0.]
        first_bytes = first.SerializeToString()
        interrupted = pb.TransitionStepRequest(transition_id=identity, inputs=[0.],
                                               expected_step=1, time_value=.5)
        pending = stub.StepTransition.future(interrupted, timeout=30)
        assert parent.poll(10), "owned server did not reach the uncommitted write"
        assert parent.recv() == ("write_uncommitted", identity, True)
        assert not pending.done(), "no response may escape the uncommitted write"
        process.terminate()  # This test's child only; not the user's service.
        process.join(timeout=10)
        assert not process.is_alive()
        assert process.exitcode is not None and process.exitcode != 0
        with pytest.raises(grpc.RpcError):
            pending.result(timeout=5)
    finally:
        if channel is not None:
            channel.close()
        if process.is_alive():
            process.terminate()
            process.join(timeout=10)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        assert not process.is_alive()
        process.close()
        parent.close()

    reference = pb.TransitionRef(transition_id=identity)
    with running(models, transition_dir=transitions) as stub:
        assert stub.GetTransition(reference, timeout=5).next_step == 1
        assert stub.StepTransition(committed, timeout=5).SerializeToString() == first_bytes
        assert stub.GetTransition(reference, timeout=5).next_step == 1
        recovered = stub.StepTransition(interrupted, timeout=5)
        assert list(recovered.outputs) == [5.5]
        assert recovered.high.model_sha256 == refs[0]["model_sha256"]
        assert recovered.low.model_sha256 == refs[1]["model_sha256"]
        assert stub.GetTransition(reference, timeout=5).next_step == 2
        assert stub.StepTransition(interrupted, timeout=5).SerializeToString() == recovered.SerializeToString()
        assert stub.GetTransition(reference, timeout=5).next_step == 2
        changed = pb.TransitionStepRequest(transition_id=identity, inputs=[1.],
                                           expected_step=1, time_value=.5)
        with pytest.raises(grpc.RpcError) as caught:
            stub.StepTransition(changed, timeout=5)
        assert caught.value.code() == grpc.StatusCode.FAILED_PRECONDITION
        assert stub.GetTransition(reference, timeout=5).next_step == 2
        following = pb.TransitionStepRequest(transition_id=identity, inputs=[0.],
                                             expected_step=2, time_value=1.)
        assert list(stub.StepTransition(following, timeout=5).outputs) == [20.]
        assert stub.GetTransition(reference, timeout=5).next_step == 3
        assert stub.CloseTransition(reference, timeout=5).ok
    with running(models, transition_dir=transitions) as stub:
        with pytest.raises(grpc.RpcError) as caught:
            stub.GetTransition(reference, timeout=5)
        assert caught.value.code() == grpc.StatusCode.NOT_FOUND
    assert _model_bytes(models) == original_models
    assert {name: (tmp_path / (name + ".onnx")).read_bytes() for name in original_sources} == original_sources
