# tests/fmu/test_fmu_emulator.py
"""
FMUEmulator 单元测试

注意：这些测试需要 ONNX step model 文件存在。
测试通过临时目录中的 fixture 创建真实 ONNX 文件。
"""
from dsnnml.export.torchscript import torchscript_export


import pytest
import torch

from dsnnml.export.onnx_exporter import ONNXExportConfig, ONNXExporter
from dsnnml.fmu.fmu_emulator import (
    FMUEmulator,
    FMUEmulatorConfig,
    FMUState,
    StatelessSurrogateEmulator,
)
from dsnnml.fmu.variable_spec import FMUVariableSpec
from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig


@pytest.fixture(scope="module")
def onnx_step_model_path(tmp_path_factory) -> str:
    """为整个测试模块创建一次 ONNX 文件"""
    tmp = tmp_path_factory.mktemp("onnx")
    config = LSTMBlackboxConfig(
        input_dim=7, output_dim=3,
        hidden_dims=[16, 8],  # 小模型，测试用
        seq_len=20, dropout=0.0,
        input_mean=[0.0] * 7, input_std=[1.0] * 7,
        output_mean=[0.0] * 3, output_std=[1.0] * 3,
    )
    model = LSTMBlackbox(config).eval()
    exporter = ONNXExporter(ONNXExportConfig(opset=18, simplify=False, export_training_model=False))
    report = exporter.export(model, tmp)
    return report.step_model_path


@pytest.fixture
def spec() -> FMUVariableSpec:
    return FMUVariableSpec.blackbox_standard()


@pytest.fixture
def fmu(onnx_step_model_path, spec) -> FMUEmulator:
    return FMUEmulator(FMUEmulatorConfig(
        onnx_step_model_path=onnx_step_model_path,
        variable_spec=spec,
        step_size_ms=1.0,
        enable_timing=True,
    ))


class TestLifecycle:
    def test_initial_state(self, fmu):
        assert fmu._state == FMUState.UNINSTANTIATED

    def test_instantiate(self, fmu):
        fmu.instantiate()
        assert fmu._state == FMUState.INSTANTIATED

    def test_full_lifecycle(self, onnx_step_model_path, spec):
        fmu = FMUEmulator(FMUEmulatorConfig(
            onnx_step_model_path=onnx_step_model_path,
            variable_spec=spec,
            step_size_ms=1.0,
        ))
        fmu.instantiate()
        fmu.enter_initialization_mode()
        fmu.exit_initialization_mode()
        assert fmu._state == FMUState.STEP_MODE
        fmu.terminate()
        assert fmu._state == FMUState.TERMINATED

    def test_step_count(self, onnx_step_model_path, spec):
        fmu = FMUEmulator(FMUEmulatorConfig(
            onnx_step_model_path=onnx_step_model_path,
            variable_spec=spec,
        ))
        fmu.instantiate()
        fmu.enter_initialization_mode()
        fmu.exit_initialization_mode()

        n_steps = 5
        for i in range(n_steps):
            fmu.do_step(i * 0.001, 0.001)

        assert fmu._step_count == n_steps
        fmu.terminate()


class TestVariableAccess:
    def test_set_and_get(self, onnx_step_model_path, spec):
        fmu = FMUEmulator(FMUEmulatorConfig(
            onnx_step_model_path=onnx_step_model_path,
            variable_spec=spec,
        ))
        fmu.instantiate()
        fmu.enter_initialization_mode()
        fmu.exit_initialization_mode()

        fmu.set_float64("N1", 8500.0)
        assert fmu._inputs["N1"] == pytest.approx(8500.0)

    def test_invalid_input_name_raises(self, onnx_step_model_path, spec):
        fmu = FMUEmulator(FMUEmulatorConfig(
            onnx_step_model_path=onnx_step_model_path,
            variable_spec=spec,
        ))
        fmu.instantiate()
        with pytest.raises(AssertionError):
            fmu.set_float64("INVALID_VAR", 1.0)

    def test_output_accessible_after_step(self, onnx_step_model_path, spec):
        fmu = FMUEmulator(FMUEmulatorConfig(
            onnx_step_model_path=onnx_step_model_path,
            variable_spec=spec,
        ))
        fmu.instantiate()
        fmu.enter_initialization_mode()
        fmu.exit_initialization_mode()

        fmu.set_inputs_batch({"N1": 8000, "N2": 12000, "Wf": 1.2,
                               "P3": 1.5e6, "T3": 750, "P_inlet": 8e4, "T_inlet": 260})
        success = fmu.do_step(0.0, 0.001)

        assert success
        outputs = fmu.get_outputs_batch()
        assert "F" in outputs
        assert "SFC" in outputs
        assert "T4" in outputs
        fmu.terminate()


class TestTiming:
    def test_timing_stats_collected(self, onnx_step_model_path, spec):
        fmu = FMUEmulator(FMUEmulatorConfig(
            onnx_step_model_path=onnx_step_model_path,
            variable_spec=spec,
            enable_timing=True,
        ))
        fmu.instantiate()
        fmu.enter_initialization_mode()
        fmu.exit_initialization_mode()

        for i in range(10):
            fmu.set_inputs_batch({"N1": 8000, "N2": 12000, "Wf": 1.2,
                                   "P3": 1.5e6, "T3": 750, "P_inlet": 8e4, "T_inlet": 260})
            fmu.do_step(i * 0.001, 0.001)

        stats = fmu.get_timing_stats()
        assert stats["count"] == pytest.approx(10.0)
        assert stats["mean_us"] > 0
        assert stats["p99_us"] >= stats["p50_us"]
        fmu.terminate()

    def test_timing_reset_on_reinit(self, onnx_step_model_path, spec):
        fmu = FMUEmulator(FMUEmulatorConfig(
            onnx_step_model_path=onnx_step_model_path,
            variable_spec=spec,
        ))
        fmu.instantiate()
        fmu.enter_initialization_mode()
        fmu.exit_initialization_mode()
        for i in range(5):
            fmu.do_step(i * 0.001, 0.001)

        # 重新初始化
        fmu.enter_initialization_mode()
        fmu.exit_initialization_mode()
        assert len(fmu._step_times_us) == 0
        assert fmu._step_count == 0
        fmu.terminate()


# ── 无状态场代理 FMU 模拟器（cond→field 向量 I/O）──────────────────
_COND_DIM, _FIELD_DIM = 4, 48


@pytest.fixture(scope="module")
def surrogate_onnx_path(tmp_path_factory) -> str:
    """导出一个 cond(4)→field(48) 的无状态 reconstruct ONNX（input=cond/output=field）。"""
    tmp = tmp_path_factory.mktemp("surrogate_onnx")
    path = tmp / "reconstruct.onnx"

    class _Recon(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(_COND_DIM, _FIELD_DIM)

        def forward(self, cond):
            return self.lin(cond)

    torchscript_export(
        _Recon().eval(), (torch.zeros(1, _COND_DIM),), str(path),
        input_names=["cond"], output_names=["field"],
        dynamic_axes={"cond": {0: "batch"}, "field": {0: "batch"}},
        opset_version=18, dynamo=False,
    )
    return str(path)


class TestStatelessSurrogateEmulator:
    def _make(self, path):
        return StatelessSurrogateEmulator(path, step_size_ms=1.0, enable_timing=True)

    def test_initial_state(self, surrogate_onnx_path):
        assert self._make(surrogate_onnx_path)._state == FMUState.UNINSTANTIATED

    def test_instantiate_infers_dims(self, surrogate_onnx_path):
        fmu = self._make(surrogate_onnx_path)
        fmu.instantiate()
        assert fmu._state == FMUState.INSTANTIATED
        assert fmu.cond_dim == _COND_DIM
        assert fmu.field_dim == _FIELD_DIM

    def test_full_lifecycle_and_field(self, surrogate_onnx_path):
        fmu = self._make(surrogate_onnx_path)
        fmu.instantiate()
        fmu.enter_initialization_mode()
        fmu.exit_initialization_mode()
        assert fmu._state == FMUState.STEP_MODE

        import numpy as np
        fmu.set_cond(np.ones(_COND_DIM, dtype=np.float32))
        assert fmu.do_step(0.0, 0.001)
        field = fmu.get_field()
        assert field.shape == (_FIELD_DIM,)
        assert np.isfinite(field).all()
        fmu.terminate()
        assert fmu._state == FMUState.TERMINATED

    def test_step_count_and_timing(self, surrogate_onnx_path):
        import numpy as np
        fmu = self._make(surrogate_onnx_path)
        fmu.instantiate()
        fmu.enter_initialization_mode()
        fmu.exit_initialization_mode()
        for i in range(8):
            fmu.set_cond(np.zeros(_COND_DIM, dtype=np.float32))
            assert fmu.do_step(i * 0.001, 0.001)
        assert fmu._step_count == 8
        stats = fmu.get_timing_stats()
        assert stats["count"] == pytest.approx(8.0)
        assert stats["p99_us"] >= stats["p50_us"]
        assert "headroom_ratio" in stats
        fmu.terminate()

    def test_timing_reset_on_reinit(self, surrogate_onnx_path):
        import numpy as np
        fmu = self._make(surrogate_onnx_path)
        fmu.instantiate()
        fmu.enter_initialization_mode()
        fmu.exit_initialization_mode()
        for i in range(4):
            fmu.set_cond(np.zeros(_COND_DIM, dtype=np.float32))
            fmu.do_step(i * 0.001, 0.001)
        fmu.enter_initialization_mode()
        fmu.exit_initialization_mode()
        assert len(fmu._step_times_us) == 0
        assert fmu._step_count == 0
        fmu.terminate()
