"""Terminate only an owned child after SQLite commit, before memory commit."""

import multiprocessing
from threading import Event

import grpc
import pytest

from dsnnml.inference import InferenceEngine
from dsnnml.inference import inference_pb2 as pb
from dsnnml.inference import inference_pb2_grpc as rpc
from dsnnml.inference.grpc_server import create_server
from dsnnml.inference.transition_store import TransitionCheckpointStore
from tests.inference.test_registry_grpc_restart import running
from tests.inference.test_session_switch import register


def _serve_at_commit(models, transitions, signal):
    engine = InferenceEngine(registry_dir=models)
    original = TransitionCheckpointStore.save

    def save(self, identity, payload, **kwargs):
        revision = original(self, identity, payload, **kwargs)
        if payload.get("next_step") == 1:
            signal.send(("committed", identity))
            # The parent terminates this test child while both in-memory tracks
            # are still at step zero and no response has been constructed.
            assert Event().wait(30), "test parent did not terminate committed child"
        return revision

    TransitionCheckpointStore.save = save
    server = create_server(engine, host="127.0.0.1", port=0, transition_dir=transitions)
    server.start()
    try:
        signal.send(("ready", server._port))
        signal.recv()
    finally:
        server.stop(0).wait(5)
        signal.close()


def test_committed_record_survives_child_exit_before_state_and_response(tmp_path):
    models, transitions = tmp_path / "models", tmp_path / "transitions"
    engine = InferenceEngine(registry_dir=models)
    refs = []
    for name, increment in (("high", 1.), ("low", 10.)):
        info = register(engine, tmp_path, name, increment)
        refs.append(dict(model_id=name, model_sha256=info.model_sha256, input_names=["x"],
            input_units=["1"], output_names=["y"], output_units=["1"]))
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_serve_at_commit, args=(str(models), str(transitions), child))
    process.start()
    child.close()
    channel = None
    try:
        assert parent.poll(20), "owned server did not become ready"
        kind, port = parent.recv()
        assert kind == "ready"
        channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        stub = rpc.InferenceServiceStub(channel)
        info = stub.CreateTransition(pb.CreateTransitionRequest(high=refs[0], low=refs[1],
            window=dict(t_start=0., t_end=1., smoothness="c1"), initial_state_policy="zero"), timeout=5)
        request = pb.TransitionStepRequest(transition_id=info.transition_id, inputs=[0.],
                                           expected_step=0, time_value=0.)
        pending = stub.StepTransition.future(request, timeout=30)
        assert parent.poll(10), "owned server did not reach the committed barrier"
        assert parent.recv() == ("committed", info.transition_id)
        assert not pending.done()
        saved = TransitionCheckpointStore(transitions).read(info.transition_id)
        assert saved["payload"]["next_step"] == 1
        process.terminate()
        process.join(timeout=10)
        assert not process.is_alive()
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
    with running(models, transition_dir=transitions) as stub:
        assert stub.GetTransition(pb.TransitionRef(transition_id=info.transition_id), timeout=5).next_step == 1
        replay = stub.StepTransition(request, timeout=5)
        assert list(replay.outputs) == [0.]
        assert replay.high.latency_us == saved["payload"]["last_response"]["high"]["latency_us"]
        request.expected_step, request.time_value = 1, .5
        assert list(stub.StepTransition(request, timeout=5).outputs) == [5.5]
        assert stub.CloseTransition(pb.TransitionRef(transition_id=info.transition_id), timeout=5).ok
