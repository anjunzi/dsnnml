# tests/inference/test_grpc_server.py
"""gRPC 推理服务集成测试（Phase 4：真 server + 真 client 端到端）。"""
import numpy as np
import pytest
import torch

from dsnnml.export.torchscript import torchscript_export

grpc = pytest.importorskip("grpc")
ort = pytest.importorskip("onnxruntime")

from dsnnml.inference import InferenceEngine  # noqa: E402
from dsnnml.inference import inference_pb2 as pb  # noqa: E402
from dsnnml.inference import inference_pb2_grpc as pb_grpc  # noqa: E402
from dsnnml.inference.grpc_server import create_server  # noqa: E402


@pytest.fixture(scope="module")
def server_stub(tmp_path_factory):
    """起本机随机端口 server + 注册有状态/无状态两模型，返回 (stub, engine)。"""
    from dsnnml.export.step_wrapper import ONNXStepWrapper
    from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig

    d = tmp_path_factory.mktemp("onnx")
    cfg = LSTMBlackboxConfig(input_dim=4, output_dim=2, hidden_dims=[16],
                             input_mean=[0.0] * 4, input_std=[1.0] * 4,
                             output_mean=[0.0] * 2, output_std=[1.0] * 2)
    w = ONNXStepWrapper(LSTMBlackbox(cfg).eval())
    torchscript_export(w, w.dummy_inputs(), str(d / "step.onnx"),
                      input_names=w.input_names(), output_names=w.output_names(),
                      opset_version=18, dynamo=False)
    net = torch.nn.Linear(3, 5).eval()
    torchscript_export(net, (torch.randn(1, 3),), str(d / "recon.onnx"),
                      input_names=["cond"], output_names=["field"],
                      dynamic_axes={"cond": {0: "b"}, "field": {0: "b"}},
                      opset_version=18, dynamo=False)

    engine = InferenceEngine()
    engine.register_model("blackbox", str(d / "step.onnx"))
    engine.register_model("recon", str(d / "recon.onnx"))
    server = create_server(engine, port=0, host="127.0.0.1")
    server.start()
    channel = grpc.insecure_channel(f"127.0.0.1:{server._port}")
    try:
        grpc.channel_ready_future(channel).result(timeout=10)
        stub = pb_grpc.InferenceServiceStub(channel)
        yield stub, engine
    finally:
        channel.close()
        server.stop(grace=None).wait(timeout=10)


@pytest.mark.parametrize("options,address", [({}, "[::]:0"), ({"host": "127.0.0.1"}, "127.0.0.1:0")])
def test_listener_address_defaults_and_override(monkeypatch, options, address):
    from dsnnml.inference import grpc_server

    class FakeServer:
        def stop(self, grace):
            import threading

            stopped = threading.Event()
            stopped.set()
            return stopped

        def add_insecure_port(self, value):
            assert value == address
            return 12345

    monkeypatch.setattr(grpc_server.grpc, "server", lambda executor: FakeServer())
    monkeypatch.setattr(grpc_server.pb_grpc, "add_InferenceServiceServicer_to_server", lambda *args: None)
    server = create_server(InferenceEngine(), port=0, **options)
    assert server._port == 12345
    assert server.stop(0).wait(5)


class TestGrpcRoundtrip:
    def test_list_models(self, server_stub):
        stub, engine = server_stub
        resp = stub.ListModels(pb.Empty())
        ids = {m.model_id: m.kind for m in resp.models}
        assert ids == {"blackbox": "stateful_step", "recon": "stateless"}
        expected = {m.model_id: m.model_sha256 for m in engine.list_models()}
        assert {m.model_id: m.model_sha256 for m in resp.models} == expected
        assert all(len(digest) == 64 for digest in expected.values())

    def test_stateful_session_flow(self, server_stub):
        stub, _ = server_stub
        s = stub.CreateSession(pb.CreateSessionRequest(model_id="blackbox"))
        assert s.kind == "stateful_step" and s.input_dim == 4
        listed = {m.model_id: m.model_sha256 for m in stub.ListModels(pb.Empty()).models}
        assert s.model_sha256 == listed["blackbox"]
        x = [1.0, 1.0, 1.0, 1.0]
        r1 = stub.Step(pb.StepRequest(session_id=s.session_id, inputs=x))
        r2 = stub.Step(pb.StepRequest(session_id=s.session_id, inputs=x))
        assert len(r1.outputs) == 2 and r1.latency_us > 0
        assert not np.allclose(r1.outputs, r2.outputs)      # 状态推进
        reset = stub.ResetSession(pb.SessionRef(session_id=s.session_id))
        assert reset == s
        r1b = stub.Step(pb.StepRequest(session_id=s.session_id, inputs=x))
        assert np.allclose(list(r1.outputs), list(r1b.outputs), atol=1e-6)
        st = stub.GetStats(pb.SessionRef(session_id=s.session_id))
        assert st.count == 3 and st.p99_us > 0
        assert stub.CloseSession(pb.SessionRef(session_id=s.session_id)).ok

    def test_stateless_predict(self, server_stub):
        stub, _ = server_stub
        x = np.random.randn(4, 3).astype(np.float32)
        resp = stub.Predict(pb.PredictRequest(model_id="recon",
                                              inputs=x.reshape(-1).tolist(), batch=4))
        assert resp.batch == 4
        assert len(resp.outputs) == 4 * 5

    def test_grpc_matches_engine_direct(self, server_stub):
        # gRPC 往返结果应与直调引擎一致（float32 精度内）
        stub, engine = server_stub
        x = np.array([[0.3, -0.2, 0.9]], dtype=np.float32)
        y_direct, _ = engine.predict("recon", x)
        resp = stub.Predict(pb.PredictRequest(model_id="recon",
                                              inputs=x.reshape(-1).tolist(), batch=1))
        assert np.allclose(y_direct.reshape(-1), list(resp.outputs), atol=1e-5)

    def test_unknown_model_maps_not_found(self, server_stub):
        stub, _ = server_stub
        with pytest.raises(grpc.RpcError) as exc:
            stub.CreateSession(pb.CreateSessionRequest(model_id="nope"))
        assert exc.value.code() == grpc.StatusCode.NOT_FOUND

    def test_bad_dim_maps_invalid_argument(self, server_stub):
        stub, _ = server_stub
        s = stub.CreateSession(pb.CreateSessionRequest(model_id="blackbox"))
        with pytest.raises(grpc.RpcError) as exc:
            stub.Step(pb.StepRequest(session_id=s.session_id, inputs=[1.0] * 9))
        assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT

    def test_nonfinite_input_maps_invalid_argument_without_state_advance(self, server_stub):
        stub, _ = server_stub
        session = stub.CreateSession(pb.CreateSessionRequest(model_id="blackbox"))
        try:
            with pytest.raises(grpc.RpcError) as exc:
                stub.Step(pb.StepRequest(session_id=session.session_id, inputs=[float("nan")] * 4))
            assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
            assert stub.GetStats(pb.SessionRef(session_id=session.session_id)).count == 0
            with pytest.raises(grpc.RpcError) as exc:
                stub.Predict(pb.PredictRequest(model_id="recon", inputs=[float("inf")] * 3, batch=1))
            assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        finally:
            stub.CloseSession(pb.SessionRef(session_id=session.session_id))
