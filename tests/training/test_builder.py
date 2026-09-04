# tests/training/test_builder.py
"""builder 配置→模型/约束/训练器 桥接单元测试"""

from pathlib import Path

import pytest
import torch

from dsnnml.models.gnn_topology import GNNTopologyModel
from dsnnml.models.lstm_blackbox import LSTMBlackbox
from dsnnml.models.pinn_framework import (
    EnergyBalanceConstraint,
    MassConservationConstraint,
    SFCConsistencyConstraint,
    TemperatureBoundConstraint,
)
from dsnnml.models.reduction import PODReducer
from dsnnml.tools.config_parser import ConfigParser
from dsnnml.training.builder import (
    build_auxiliary_model,
    build_constraints,
    build_distortion_surrogate,
    build_model,
    build_parquet_config,
    build_pod_reducer,
    build_trainer_config,
)

_ROOT = Path(__file__).parent.parent.parent


@pytest.fixture
def cfg():
    parser = ConfigParser(_ROOT / "configs" / "shared_defaults.yaml")
    result = parser.parse(_ROOT / "configs" / "subjects" / "aero_performance.yaml")
    assert result.is_valid, [str(e) for e in result.errors]
    return result.config


@pytest.fixture
def dist_cfg():
    parser = ConfigParser(_ROOT / "configs" / "shared_defaults.yaml")
    result = parser.parse(_ROOT / "configs" / "subjects" / "distortion.yaml")
    assert result.is_valid, [str(e) for e in result.errors]
    return result.config


def _lowrank_field(n=300, d=40, k=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    b, _ = torch.linalg.qr(torch.randn(d, k, generator=g))
    coeffs = torch.randn(n, k, generator=g) * torch.linspace(5, 1, k)
    coeffs = coeffs - coeffs.mean(dim=0)
    return torch.randn(d, generator=g) + coeffs @ b.t()


class TestBuildModel:
    def test_returns_lstm(self, cfg):
        model = build_model(cfg)
        assert isinstance(model, LSTMBlackbox)

    def test_dims_from_specs(self, cfg):
        model = build_model(cfg)
        assert model.config.input_dim == 7
        assert model.config.output_dim == 3
        assert model.config.input_variables[0] == "N1"
        assert model.config.output_variables == ["F", "SFC", "T4"]

    def test_arch_params_from_config(self, cfg):
        model = build_model(cfg)
        assert model.config.hidden_dims == [256, 128, 64]
        assert model.config.seq_len == 200
        assert model.config.dropout == pytest.approx(0.1)

    def test_stats_written_back(self, cfg):
        stats = {
            "input_mean": [0.0] * 7, "input_std": [1.0] * 7,
            "output_mean": [1.0, 2.0, 3.0], "output_std": [1.0, 1.0, 1.0],
        }
        model = build_model(cfg, stats)
        assert model.config.output_mean == [1.0, 2.0, 3.0]

    def test_unsupported_architecture_raises(self, cfg):
        cfg.model.primary.architecture = "GNNTopologyModel"
        with pytest.raises(ValueError, match="不支持的架构"):
            build_model(cfg)


class TestBuildConstraints:
    def test_known_equation_built(self, cfg):
        # aero_performance: equations=[mass_conservation, energy_conservation]
        constraints, warnings = build_constraints(cfg)
        names = [c.name for c in constraints]
        assert "mass_conservation" in names
        assert any(isinstance(c, MassConservationConstraint) for c in constraints)

    def test_energy_conservation_built(self, cfg):
        # energy_conservation 已实现：应装配 EnergyBalanceConstraint（三大守恒之能量）
        constraints, warnings = build_constraints(cfg)
        names = [c.name for c in constraints]
        assert "energy_conservation" in names
        assert any(isinstance(c, EnergyBalanceConstraint) for c in constraints)
        # aero_performance 无 W_air 输入 → 走简化版（隐含油气比物理带）
        ec = next(c for c in constraints if isinstance(c, EnergyBalanceConstraint))
        assert ec.W_air_idx is None

    def test_unknown_equation_warned_and_skipped(self, cfg):
        # 真正未实现的方程仍跳过并告警
        cfg.model.pinn.equations = ["mass_conservation", "k_epsilon_turbulence"]
        constraints, warnings = build_constraints(cfg)
        names = [c.name for c in constraints]
        assert "k_epsilon_turbulence" not in names
        assert any("k_epsilon_turbulence" in w for w in warnings)

    def test_indices_resolved_from_variable_names(self, cfg):
        # 加入需要多变量索引的约束，验证用变量名反查
        cfg.model.pinn.equations = ["temperature_bound", "sfc_consistency"]
        constraints, warnings = build_constraints(cfg)
        by_name = {c.name: c for c in constraints}
        temp = by_name["temperature_bound"]
        assert isinstance(temp, TemperatureBoundConstraint)
        assert temp.T4_idx == 2   # output [F,SFC,T4] → T4=2
        assert temp.T3_idx == 4   # input [...,T3,...] → T3=4
        sfc = by_name["sfc_consistency"]
        assert isinstance(sfc, SFCConsistencyConstraint)
        assert (sfc.F_idx, sfc.SFC_idx, sfc.Wf_idx) == (0, 1, 2)

    def test_pinn_disabled_returns_empty(self, cfg):
        cfg.model.pinn.enabled = False
        constraints, warnings = build_constraints(cfg)
        assert constraints == []

    def test_missing_variable_skipped(self, cfg):
        # 去掉 T3 输入，temperature_bound 应被跳过并告警
        cfg.model.primary.input_spec.variables = [
            v for v in cfg.model.primary.input_spec.variables if v.name != "T3"
        ]
        cfg.model.pinn.equations = ["temperature_bound"]
        constraints, warnings = build_constraints(cfg)
        assert constraints == []
        assert any("temperature_bound" in w for w in warnings)


class TestBuildParquetConfig:
    def test_maps_data_pipeline_fields(self, cfg):
        pc = build_parquet_config(cfg)
        assert pc.seq_len == 200                       # windower.seq_len
        assert pc.batch_size == 64                     # training.batch_size
        assert pc.input_variables[0] == "N1"
        assert pc.output_variables == ["F", "SFC", "T4"]
        assert abs(pc.train_ratio + pc.val_ratio + pc.test_ratio - 1.0) < 1e-9

    def test_variable_mapping_carried(self, cfg):
        # aero_performance reader.variable_mapping: Fn→F, n1_rpm→N1, n2_rpm→N2
        pc = build_parquet_config(cfg)
        assert pc.variable_mapping.get("Fn") == "F"
        assert pc.variable_mapping.get("n1_rpm") == "N1"


class TestBuildTrainerConfig:
    def test_maps_training_fields(self, cfg):
        tc = build_trainer_config(cfg, device="cpu")
        assert tc.epochs == 100
        assert tc.lr == pytest.approx(3.0e-4)
        assert tc.device == "cpu"
        assert tc.output_variables == ["F", "SFC", "T4"]

    def test_early_stopping_mapped(self, cfg):
        tc = build_trainer_config(cfg)
        assert tc.early_stopping_patience == cfg.training.early_stopping.patience


class TestBuildAuxiliary:
    def test_returns_gnn(self, dist_cfg):
        aux = build_auxiliary_model(dist_cfg)
        assert isinstance(aux, GNNTopologyModel)

    def test_cond_dim_from_input_spec(self, dist_cfg):
        # distortion.yaml auxiliary.input_spec: [baffle_position_x, baffle_opening_theta, DPCP, DPTOT]
        aux = build_auxiliary_model(dist_cfg)
        assert aux.config.cond_dim == 4
        assert aux.config.input_variables[0] == "baffle_position_x"
        assert aux.config.output_variables == ["distortion_field_reconstructed"]

    def test_topology_from_config(self, dist_cfg):
        aux = build_auxiliary_model(dist_cfg)
        assert aux.config.n_rings == 8
        assert aux.config.n_sectors == 24
        assert aux.n_nodes == 192               # N = 8 × 24
        assert aux.field_dim == 192             # field_dim 缺省 = N

    def test_arch_params_from_config(self, dist_cfg):
        aux = build_auxiliary_model(dist_cfg)
        assert aux.config.pod_modes == 12
        assert aux.config.hidden_dim == 64
        assert aux.config.n_layers == 3

    def test_aggregator_defaults_to_sage(self, dist_cfg):
        # 未声明 aggregator → 默认 sage（满足 FMU p99 预算的生产路径）
        aux = build_auxiliary_model(dist_cfg)
        assert aux.config.aggregator == "sage"

    def test_aggregator_gat_opt_in(self, dist_cfg):
        # 配置可显式选用 GAT 二期（含 n_heads / attn_leaky_slope）
        dist_cfg.model.auxiliary.config.update(
            {"aggregator": "gat", "n_heads": 4, "attn_leaky_slope": 0.1}
        )
        aux = build_auxiliary_model(dist_cfg)
        assert aux.config.aggregator == "gat"
        assert aux.config.n_heads == 4
        assert aux.config.attn_leaky_slope == 0.1
        assert hasattr(aux, "nbr_idx") and hasattr(aux, "nbr_mask")

    def test_no_auxiliary_returns_none(self, cfg):
        # aero_performance 无 auxiliary 段
        assert build_auxiliary_model(cfg) is None

    def test_unsupported_aux_raises(self, dist_cfg):
        dist_cfg.model.auxiliary.architecture = "LSTMBlackbox"
        with pytest.raises(ValueError, match="不支持的辅助架构"):
            build_auxiliary_model(dist_cfg)


class TestBuildPODReducer:
    def test_fits_reducer(self, dist_cfg):
        reducer, report = build_pod_reducer(_lowrank_field(), dist_cfg)
        assert isinstance(reducer, PODReducer)
        assert report.field_dim == 40          # _lowrank_field d=40
        assert report.n_snapshots == 300
        assert 1 <= report.n_modes <= 6        # 真实秩 k=6

    def test_field_variables_metadata(self, dist_cfg):
        reducer, _ = build_pod_reducer(_lowrank_field(), dist_cfg)
        assert reducer.config.field_variables == ["distortion_field_reconstructed"]

    def test_explicit_n_modes(self, dist_cfg):
        _, report = build_pod_reducer(_lowrank_field(), dist_cfg, n_modes=4)
        assert report.n_modes == 4

    def test_no_cfg_still_fits(self):
        reducer, report = build_pod_reducer(_lowrank_field())
        assert isinstance(reducer, PODReducer)
        assert reducer.config.field_variables == []


class TestBuildDistortionSurrogate:
    def test_returns_attached_gnn(self, dist_cfg):
        gnn, reducer, report = build_distortion_surrogate(dist_cfg, _lowrank_field())
        assert isinstance(gnn, GNNTopologyModel)
        assert isinstance(reducer, PODReducer)
        # GNN 的 pod_modes / field_dim 强制对齐 POD 拟合结果
        assert gnn.config.pod_modes == report.n_modes
        assert gnn.field_dim == report.field_dim == 40
        assert gnn._pod_attached is True

    def test_reconstruct_shape(self, dist_cfg):
        gnn, _, _ = build_distortion_surrogate(dist_cfg, _lowrank_field())
        gnn.eval()
        cond = torch.randn(5, 4)               # (B, cond_dim)
        field = gnn.reconstruct(cond)
        assert field.shape == (5, 40)          # 还原到 POD 场维 D

    def test_topology_preserved_from_config(self, dist_cfg):
        # 拓扑参数仍取自 auxiliary.config（只有 pod_modes/field_dim 对齐 POD）
        gnn, _, _ = build_distortion_surrogate(dist_cfg, _lowrank_field())
        assert gnn.config.n_rings == 8
        assert gnn.config.n_sectors == 24
        assert gnn.config.hidden_dim == 64

    def test_missing_auxiliary_raises(self, cfg):
        with pytest.raises(ValueError, match="auxiliary"):
            build_distortion_surrogate(cfg, _lowrank_field())


_SUBJECT_DIR = _ROOT / "configs" / "subjects"
_ALL_SUBJECTS = sorted(p.name for p in _SUBJECT_DIR.glob("*.yaml"))


class TestAllSubjectsBuild:
    """全部 6 个科目配置都能 parse→build（防配置漂移；后端联调前的一键回归）。

    既有用例只覆盖 aero_performance + distortion 两科；其余 4 科若 YAML 漂移
    （变量名/维度/缺段）在真实数据联调时才暴露就晚了。这里参数化锁住
    「6 科全部能解析且装配出主模型/训练器」的契约。
    """

    @pytest.mark.parametrize("subject", _ALL_SUBJECTS)
    def test_parses_and_builds(self, subject):
        parser = ConfigParser(_ROOT / "configs" / "shared_defaults.yaml")
        result = parser.parse(_SUBJECT_DIR / subject)
        assert result.is_valid, [str(e) for e in result.errors]
        c = result.config

        primary = build_model(c)
        assert isinstance(primary, LSTMBlackbox)
        assert primary.config.input_dim > 0
        assert primary.config.output_dim > 0

        tc = build_trainer_config(c)
        assert tc.epochs > 0

        # 声明了 auxiliary 的科目（如 distortion）须能装配出 GNN 代理
        if c.model.auxiliary is not None:
            aux = build_auxiliary_model(c)
            assert isinstance(aux, GNNTopologyModel)

    def test_all_six_subjects_present(self):
        # 配置目录漂移（漏放/多放科目）也应被发现
        assert len(_ALL_SUBJECTS) == 6
