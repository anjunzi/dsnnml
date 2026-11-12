"""Post-commit transport faults on loopback; no physical network outage claim."""

from threading import Event

import grpc
import pytest

from dsnnml.inference import inference_pb2 as pb
from dsnnml.inference import inference_pb2_grpc as rpc
from dsnnml.inference.grpc_server import InferenceServicer, create_server
from tests.inference.test_stateful_transition import setup


@pytest.mark.parametrize("fault", ["abort", "cancel"])
def test_postcommit_response_loss_replays_without_advancing(tmp_path, monkeypatch, fault):
    engine, refs, window = setup(tmp_path)
    committed, release = Event(), Event()
    saved, executions = [], []
    original_rpc = InferenceServicer.StepTransition
    original_step = engine.paired_step_with_identity

    def counted(*args, **kwargs):
        result = original_step(*args, **kwargs)
        executions.append(result)
        return result

    def lose_first_response(self, request, context):
        response = original_rpc(self, request, context)
        if request.expected_step == 0 and not saved:
            saved.append(response.SerializeToString())
            committed.set()
            if fault == "abort":
                context.abort(grpc.StatusCode.UNAVAILABLE, "injected after commit")
            assert release.wait(5)
        return response

    monkeypatch.setattr(engine, "paired_step_with_identity", counted)
    monkeypatch.setattr(InferenceServicer, "StepTransition", lose_first_response)
    server = create_server(engine, port=0, host="127.0.0.1")
    server.start()
    try:
        with grpc.insecure_channel(f"127.0.0.1:{server._port}") as channel:
            stub = rpc.InferenceServiceStub(channel)
            info = stub.CreateTransition(pb.CreateTransitionRequest(high=refs[0], low=refs[1],
                window=window, initial_state_policy="zero"), timeout=5)
            ref = pb.TransitionRef(transition_id=info.transition_id)
            request = pb.TransitionStepRequest(transition_id=info.transition_id, inputs=[0.],
                                               expected_step=0, time_value=0.)
            pending = stub.StepTransition.future(request, timeout=10)
            assert committed.wait(5)
            if fault == "cancel":
                assert pending.cancel()
                with pytest.raises(grpc.FutureCancelledError):
                    pending.result()
            else:
                with pytest.raises(grpc.RpcError) as caught:
                    pending.result(timeout=5)
                assert caught.value.code() == grpc.StatusCode.UNAVAILABLE
            release.set()
            assert stub.GetTransition(ref, timeout=5).next_step == 1
            assert stub.StepTransition(request, timeout=5).SerializeToString() == saved[0]
            assert len(executions) == 1
            request.expected_step, request.time_value = 1, .5
            assert list(stub.StepTransition(request, timeout=5).outputs) == [5.5]
            assert len(executions) == 2
            assert stub.GetTransition(ref, timeout=5).next_step == 2
            assert stub.CloseTransition(ref, timeout=5).ok
            with pytest.raises(grpc.RpcError) as caught:
                stub.StepTransition(request, timeout=5)
            assert caught.value.code() == grpc.StatusCode.NOT_FOUND
    finally:
        release.set()
        assert server.stop(0).wait(5)
    assert not engine._sessions
