from threading import Event
from types import SimpleNamespace

import grpc
import pytest

from dsnnml.inference import inference_pb2 as pb
from dsnnml.inference import inference_pb2_grpc as rpc
from dsnnml.inference.grpc_server import InferenceServicer, create_server
from tests.inference.test_stateful_transition import setup


@pytest.mark.parametrize("mode", ["cancel", "stop"])
def test_inflight_cancel_prevents_state_commit(tmp_path, monkeypatch, mode):
    engine, refs, window = setup(tmp_path)
    canceled = Event()
    original_rpc = InferenceServicer.StepTransition

    def observed(self, request, context):
        if request.expected_step == 1:
            context.add_callback(canceled.set)
        return original_rpc(self, request, context)

    monkeypatch.setattr(InferenceServicer, "StepTransition", observed)
    server = create_server(engine, port=0, host="127.0.0.1")
    entered, release = Event(), Event()
    server.start()
    try:
        with grpc.insecure_channel(f"127.0.0.1:{server._port}") as channel:
            stub = rpc.InferenceServiceStub(channel)
            info = stub.CreateTransition(pb.CreateTransitionRequest(high=refs[0], low=refs[1], window=window,
                                         initial_state_policy="zero"), timeout=5)
            request = pb.TransitionStepRequest(transition_id=info.transition_id, inputs=[0.], time_value=0., expected_step=0)
            stub.StepTransition(request, timeout=5)
            original = engine._models["low"]["session"]

            def paused(*args):
                entered.set()
                assert release.wait(5)
                return original.run(*args)

            engine._models["low"]["session"] = SimpleNamespace(run=paused)
            request.time_value = .5
            request.expected_step = 1
            pending = stub.StepTransition.future(request, timeout=10)
            assert entered.wait(5)
            if mode == "cancel":
                assert pending.cancel()
                with pytest.raises(grpc.FutureCancelledError):
                    pending.result()
            else:
                stopped = server.stop(0)
                assert not stopped.is_set()
                with pytest.raises(grpc.RpcError):
                    pending.result(timeout=5)
            assert canceled.wait(5)  # Server observed cancellation before native call returns.
            release.set()
            if mode == "cancel":
                current = stub.GetTransition(pb.TransitionRef(transition_id=info.transition_id), timeout=5)
                assert current.next_step == 1 and current.last_time == 0.
                engine._models["low"]["session"] = original
                result = stub.StepTransition(request, timeout=5)
                assert list(result.outputs) == [5.5]
            else:
                assert stopped.wait(5)
                assert not engine._sessions
    finally:
        release.set()
        assert server.stop(0).wait(5)
