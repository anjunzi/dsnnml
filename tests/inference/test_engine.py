# tests/inference/test_engine.py
"""推理引擎单测（Phase 4：模型仓/会话/有状态 step/无状态 predict/统计/防御）。"""
import os

import numpy as np
import pytest
import torch

from dsnnml.export.torchscript import torchscript_export
from dsnnml.inference import EngineError, InferenceEngine

ort = pytest.importorskip("onnxruntime")


@pytest.fixture(scope="module")
def stateful_onnx(tmp_path_factory):
    """小 LSTM step 模型（x_t + h/c → y_t + h/c）。"""
    from dsnnml.export.step_wrapper import ONNXStepWrapper
    from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
    cfg = LSTMBlackboxConfig(input_dim=4, output_dim=2, hidden_dims=[16, 8],
                             input_mean=[0.0] * 4, input_std=[1.0] * 4,
                             output_mean=[0.0] * 2, output_std=[1.0] * 2)
    w = ONNXStepWrapper(LSTMBlackbox(cfg).eval())
    path = tmp_path_factory.mktemp("onnx") / "step.onnx"
    torchscript_export(w, w.dummy_inputs(), str(path),
                      input_names=w.input_names(), output_names=w.output_names(),
                      opset_version=18, dynamo=False)
    return str(path)


@pytest.fixture(scope="module")
def stateless_onnx(tmp_path_factory):
    """无状态 cond→field 模型（单输入单输出）。"""
    net = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.ReLU(),
                              torch.nn.Linear(16, 5)).eval()
    path = tmp_path_factory.mktemp("onnx") / "recon.onnx"
    torchscript_export(net, (torch.randn(1, 3),), str(path),
                      input_names=["cond"], output_names=["field"],
                      dynamic_axes={"cond": {0: "b"}, "field": {0: "b"}},
                      opset_version=18, dynamo=False)
    return str(path)


def test_device_is_explicit_and_never_falls_back(stateless_onnx):
    engine = InferenceEngine()
    engine.register_model("vector", stateless_onnx)
    assert engine.device == "cpu"
    assert engine.execution_info("vector")["provider"] == "CPUExecutionProvider"
    for invalid in ("auto", "cuda", "cuda:-1", "cuda:01", "cuda:9999", None):
        with pytest.raises(EngineError):
            InferenceEngine(device=invalid)
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        with pytest.raises(EngineError, match="CUDAExecutionProvider"):
            InferenceEngine(device="cuda:0")


@pytest.mark.skipif("DSNNML_TEST_ORT_CUDA" not in os.environ, reason="requires explicit CUDA ORT acceptance")
def test_cuda_identity_only_does_not_count_as_computation(tmp_path):
    path = tmp_path / "noop.onnx"
    torchscript_export(torch.nn.Identity().eval(), (torch.ones(1, 3),), str(path),
                       input_names=["x"], output_names=["y"], opset_version=18, dynamo=False)
    gpu = InferenceEngine(device=os.environ["DSNNML_TEST_ORT_CUDA"])
    gpu.register_model("noop", str(path))
    for _ in range(2):
        with pytest.raises(EngineError):
            gpu.predict("noop", np.ones((1, 3), dtype=np.float32))
        assert not gpu.execution_info("noop")["cuda_ops"]


@pytest.mark.skipif("DSNNML_TEST_ORT_CUDA" not in os.environ, reason="requires explicit CUDA ORT acceptance")
def test_cuda_step_and_vector_match_cpu_with_kernel_evidence(stateful_onnx, stateless_onnx):
    device = os.environ["DSNNML_TEST_ORT_CUDA"]
    cpu, gpu = InferenceEngine(), InferenceEngine(device=device)
    from dsnnml.inference.benchmark import benchmark_registered_model
    from dsnnml.inference.sensitivity import analyze_registered_model
    from dsnnml.inference.transition import transition_registered_models

    with pytest.raises(EngineError, match="CPU"):
        benchmark_registered_model(gpu, "vector", "", [])
    with pytest.raises(EngineError, match="CPU"):
        analyze_registered_model(gpu, "vector", "", {}, output_index=0, input_units=[],
                                 output_name="y", output_unit="x")
    with pytest.raises(EngineError, match="CPU"):
        transition_registered_models(gpu, {}, {}, [], [], {})
    for engine in (cpu, gpu):
        engine.register_model("step", stateful_onnx)
        engine.register_model("vector", stateless_onnx)
    assert not gpu.execution_info("step")["cuda_ops"]
    for batch in (1, 2, 4):
        data = np.arange(3 * batch, dtype=np.float32).reshape(batch, 3)
        np.testing.assert_allclose(gpu.predict("vector", data)[0], cpu.predict("vector", data)[0],
                                   rtol=1e-4, atol=1e-6)
    pairs = [(engine.create_session("step"), engine.create_session("step")) for engine in (cpu, gpu)]
    for step in range(3):
        values = np.full(4, step + 1, dtype=np.float32)
        expected, actual = [engine.step(pair[0].session_id, values)[0]
                            for engine, pair in zip((cpu, gpu), pairs)]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-6)
        states = [engine.snapshot_paired_sessions(*pair)["high"]["states"]
                  for engine, pair in zip((cpu, gpu), pairs)]
        for name, value in states[0].items():
            assert np.any(value)
            np.testing.assert_allclose(states[1][name], value, rtol=1e-4, atol=1e-6)
    for name, ops in (("step", {"LSTM"}), ("vector", {"Gemm", "MatMul", "FusedGemm"})):
        proof = gpu.execution_info(name)
        assert proof["device"] == device and proof["provider"] == "CUDAExecutionProvider"
        assert ops.intersection(proof["cuda_ops"]), proof
        print(name, proof)


class TestModelStore:
    def test_kind_detection(self, stateful_onnx, stateless_onnx):
        eng = InferenceEngine()
        m1 = eng.register_model("bb", stateful_onnx)
        m2 = eng.register_model("gnn", stateless_onnx)
        assert m1.kind == "stateful_step" and m1.input_dim == 4 and m1.output_dim == 2
        assert m1.state_names == ["h_0", "c_0", "h_1", "c_1"]
        assert m2.kind == "stateless" and m2.input_dim == 3 and m2.output_dim == 5
        assert {m.model_id for m in eng.list_models()} == {"bb", "gnn"}

    def test_unknown_model_raises(self):
        eng = InferenceEngine()
        with pytest.raises(EngineError, match="未知模型"):
            eng.create_session("nope")


class TestStatefulSession:
    def test_state_evolves_and_reset(self, stateful_onnx):
        eng = InferenceEngine()
        eng.register_model("bb", stateful_onnx)
        s = eng.create_session("bb")
        x = np.ones(4, dtype=np.float32)
        y1, _ = eng.step(s.session_id, x)
        y2, _ = eng.step(s.session_id, x)          # 同输入、状态已推进 → 输出不同
        assert y1.shape == (2,)
        assert not np.allclose(y1, y2)
        eng.reset_session(s.session_id)            # 归零 → 重现首步输出
        y1b, _ = eng.step(s.session_id, x)
        assert np.allclose(y1, y1b, atol=1e-6)

    def test_sessions_isolated(self, stateful_onnx):
        # 两个会话各自维护状态，互不串扰
        eng = InferenceEngine()
        eng.register_model("bb", stateful_onnx)
        sa = eng.create_session("bb")
        sb = eng.create_session("bb")
        x = np.ones(4, dtype=np.float32)
        eng.step(sa.session_id, x)                 # 推进 A
        ya2, _ = eng.step(sa.session_id, x)
        yb1, _ = eng.step(sb.session_id, x)        # B 首步 = 零状态
        assert not np.allclose(ya2, yb1)

    def test_stats(self, stateful_onnx):
        eng = InferenceEngine()
        eng.register_model("bb", stateful_onnx)
        s = eng.create_session("bb")
        for _ in range(20):
            eng.step(s.session_id, np.zeros(4, dtype=np.float32))
        st = eng.session_stats(s.session_id)
        assert st["count"] == 20
        assert 0 < st["p50_us"] <= st["p99_us"]

    def test_close_and_dim_check(self, stateful_onnx):
        eng = InferenceEngine()
        eng.register_model("bb", stateful_onnx)
        s = eng.create_session("bb")
        with pytest.raises(EngineError, match="输入维"):
            eng.step(s.session_id, np.zeros(9, dtype=np.float32))
        eng.close_session(s.session_id)
        with pytest.raises(EngineError, match="未知会话"):
            eng.step(s.session_id, np.zeros(4, dtype=np.float32))


class TestStatelessPredict:
    def test_batch_predict(self, stateless_onnx):
        eng = InferenceEngine()
        eng.register_model("gnn", stateless_onnx)
        y, lat = eng.predict("gnn", np.random.randn(7, 3).astype(np.float32))
        assert y.shape == (7, 5)
        assert lat > 0

    def test_stateful_rejected_by_predict(self, stateful_onnx):
        eng = InferenceEngine()
        eng.register_model("bb", stateful_onnx)
        with pytest.raises(EngineError, match="会话式"):
            eng.predict("bb", np.zeros((1, 4), dtype=np.float32))


class TestDynamicAxes:
    def test_register_production_dynamic_axes_model(self, tmp_path):
        # 生产 runner 导出的 step ONNX 带符号 batch 维（回归：引擎须按 batch=1 解析）
        from dsnnml.export.step_wrapper import ONNXStepWrapper
        from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
        cfg = LSTMBlackboxConfig(input_dim=4, output_dim=2, hidden_dims=[8],
                                 input_mean=[0.0] * 4, input_std=[1.0] * 4,
                                 output_mean=[0.0] * 2, output_std=[1.0] * 2)
        w = ONNXStepWrapper(LSTMBlackbox(cfg).eval())
        path = tmp_path / "dyn.onnx"
        dyn = {n: {0: "batch"} for n in w.input_names() + w.output_names()}
        torchscript_export(w, w.dummy_inputs(), str(path),
                          input_names=w.input_names(), output_names=w.output_names(),
                          dynamic_axes=dyn, opset_version=18, dynamo=False)
        eng = InferenceEngine()
        m = eng.register_model("dyn", str(path))       # 修复前此处抛 int('batch')
        assert m.kind == "stateful_step" and m.input_dim == 4
        s = eng.create_session("dyn")
        y, _ = eng.step(s.session_id, np.ones(4, dtype=np.float32))
        assert y.shape == (2,) and np.isfinite(y).all()
