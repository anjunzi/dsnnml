# tests/training/test_report.py
"""ModelReportGenerator 模型卡片单元测试"""

import json

import pytest
import torch

from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
from dsnnml.training.metrics import compute_metrics
from dsnnml.training.report import SCHEMA_VERSION, ModelReportGenerator
from dsnnml.training.trainer import TrainingResult


@pytest.fixture
def model() -> LSTMBlackbox:
    cfg = LSTMBlackboxConfig(
        input_dim=7, output_dim=3,
        input_variables=["N1", "N2", "Wf", "P3", "T3", "P_inlet", "T_inlet"],
        output_variables=["F", "SFC", "T4"],
        hidden_dims=[16], seq_len=8, dropout=0.0,
        output_mean=[5.0e4, 2.5e-5, 1.0e3],
        output_std=[1.0e4, 5.0e-6, 2.0e2],
    )
    return LSTMBlackbox(cfg)


@pytest.fixture
def metrics():
    preds = torch.randn(20, 3) * 10 + 100
    targets = preds + torch.randn(20, 3) * 0.1
    return compute_metrics(preds, targets, ["F", "SFC", "T4"])


class TestModelCard:
    def test_generate_basic_fields(self, model, metrics):
        gen = ModelReportGenerator()
        card = gen.generate(
            model=model, metrics=metrics,
            job_id="J1", subject_id="S1", subject_name="性能试验",
            architecture="LSTMBlackbox",
            input_variables=["N1", "N2", "Wf", "P3", "T3", "P_inlet", "T_inlet"],
            output_variables=["F", "SFC", "T4"],
        )
        d = card.to_dict()
        assert d["schema_version"] == SCHEMA_VERSION
        assert d["job_id"] == "J1"
        assert d["subject_id"] == "S1"
        assert d["architecture"] == "LSTMBlackbox"
        assert d["num_params"] == sum(p.numel() for p in model.parameters())
        assert d["output_variables"] == ["F", "SFC", "T4"]
        assert d["generated_at"].endswith("Z")

    def test_normalization_extracted_from_model(self, model, metrics):
        gen = ModelReportGenerator()
        card = gen.generate(model=model, metrics=metrics)
        norm = card.to_dict()["normalization"]
        assert norm["output_mean"] == pytest.approx([5.0e4, 2.5e-5, 1.0e3])
        assert norm["output_std"] == pytest.approx([1.0e4, 5.0e-6, 2.0e2])

    def test_evaluation_block_has_per_variable(self, model, metrics):
        gen = ModelReportGenerator()
        card = gen.generate(model=model, metrics=metrics,
                            output_variables=["F", "SFC", "T4"])
        ev = card.to_dict()["evaluation"]
        assert "summary" in ev and "per_variable" in ev
        assert set(ev["per_variable"].keys()) == {"F", "SFC", "T4"}
        assert "r2" in ev["summary"]

    def test_training_block_from_result(self, model, metrics):
        result = TrainingResult(
            history=[{"epoch": i} for i in range(1, 11)],
            best_epoch=7, best_val_loss=1.2e-3,
            best_metrics=None, best_checkpoint_path="ckpt/best.pt",
        )
        gen = ModelReportGenerator()
        card = gen.generate(
            model=model, metrics=metrics, training_result=result,
            hyperparams={"epochs": 100, "lr": 3e-4},
        )
        tr = card.to_dict()["training"]
        assert tr["best_epoch"] == 7
        assert tr["best_val_loss"] == pytest.approx(1.2e-3)
        assert tr["epochs_run"] == 10
        assert tr["stopped_early"] is True   # best 7 < 10 epochs run
        assert tr["lr"] == 3e-4

    def test_pinn_wrapper_normalization(self, model, metrics):
        # 兼容 PINN 包装器：从 base_model 取归一化 buffer
        from dsnnml.models.pinn_framework import PINNConstraintFramework
        pinn = PINNConstraintFramework(model, constraints=[])
        gen = ModelReportGenerator()
        card = gen.generate(model=pinn, metrics=metrics)
        norm = card.to_dict()["normalization"]
        assert norm["output_mean"] == pytest.approx([5.0e4, 2.5e-5, 1.0e3])

    def test_save_writes_valid_json(self, model, metrics, tmp_path):
        gen = ModelReportGenerator()
        card = gen.generate(model=model, metrics=metrics, job_id="J9")
        out = gen.save(card, tmp_path / "cards" / "J9.json")
        assert out.exists()
        with out.open("r", encoding="utf-8") as f:
            loaded = json.load(f)
        assert loaded["job_id"] == "J9"
        assert loaded["schema_version"] == SCHEMA_VERSION
