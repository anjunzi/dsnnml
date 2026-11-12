import grpc
import pytest

from dsnnml.inference import inference_pb2 as pb
from dsnnml.inference import inference_pb2_grpc as rpc
from dsnnml.inference.grpc_server import create_server
from tests.inference.test_stateful_transition import setup


def test_real_grpc_transition_and_server_cleanup(tmp_path):
    engine, refs, window = setup(tmp_path)
    server = create_server(engine, port=0, host="127.0.0.1")
    server.start()
    try:
        with grpc.insecure_channel(f"127.0.0.1:{server._port}") as channel:
            stub = rpc.InferenceServiceStub(channel)
            request = pb.CreateTransitionRequest(high=refs[0], low=refs[1], window=window, initial_state_policy="zero")
            info = stub.CreateTransition(request, timeout=5)
            assert info.next_step == 0 and not info.HasField("last_time")
            ref = pb.TransitionRef(transition_id=info.transition_id)
            for i, t, expected in ((0, 0., 0.), (1, .5, 5.5), (2, 1., 20.)):
                step = pb.TransitionStepRequest(transition_id=info.transition_id, inputs=[0.], time_value=t, expected_step=i)
                result = stub.StepTransition(step, timeout=5)
                assert list(result.outputs) == [expected]
                assert result.completed_step == i and result.time_value == t
                assert result.high.model_sha256 == refs[0]["model_sha256"]
                assert result.low.model_sha256 == refs[1]["model_sha256"]
            assert stub.StepTransition(step, timeout=5) == result
            step.inputs[0] = 1.
            with pytest.raises(grpc.RpcError) as caught:
                stub.StepTransition(step, timeout=5)
            assert caught.value.code() == grpc.StatusCode.FAILED_PRECONDITION
            with pytest.raises(grpc.RpcError) as caught:
                stub.StepTransition(pb.TransitionStepRequest(transition_id=info.transition_id, inputs=[0.]), timeout=5)
            assert caught.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            current = stub.GetTransition(ref, timeout=5)
            assert current.next_step == 3 and current.last_time == 1.
            assert stub.CloseTransition(ref, timeout=5).ok
            assert not engine._sessions
            with pytest.raises(grpc.RpcError) as caught:
                stub.GetTransition(ref, timeout=5)
            assert caught.value.code() == grpc.StatusCode.NOT_FOUND
            stub.CreateTransition(request, timeout=5)
            assert len(engine._sessions) == 2
    finally:
        assert server.stop(0).wait(5)
    assert not engine._sessions
