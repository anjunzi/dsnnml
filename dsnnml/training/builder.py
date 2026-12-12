# dsnnml/training/builder.py
"""
训练快照 → 模型/训练器桥接层，消费算法服务内部的 TrainingConfig。

生产适配器把完整模型图转换为 TrainingConfig 数据类；本模块将其装配为可训练对象：
    TrainingConfig
      ├── model.primary        → LSTMBlackbox（架构 + 输入/输出变量 + 超参）
      ├── model.pinn.equations → [PhysicalConstraint]（按变量名解析列索引）
      └── training             → TrainerConfig

约束索引解析：约束类用列索引（F_idx/T4_idx/...）定位变量，而配置里只有变量名。
本模块据 input_spec / output_spec 的变量名列表用 .index() 反查索引，做到与具体
排列无关；未知方程（如 energy_conservation 在零维黑匣暂无实现）记入 warnings 跳过。

不做：数据加载（交给 data 管线）、训练执行（交给 Trainer）。只负责"装配"。
"""

from __future__ import annotations

import logging
import typing as _typing

import torch

from dsnnml.models.gnn_topology import GNNTopologyConfig, GNNTopologyModel
from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
from dsnnml.models.pinn_framework import (
    EnergyBalanceConstraint,
    MassConservationConstraint,
    PhysicalConstraint,
    SFCConsistencyConstraint,
    TemperatureBoundConstraint,
    ThrustMonotonicityConstraint,
)
from dsnnml.models.reduction import PODFitReport, PODReducer
from dsnnml.training.config import TrainingConfig
from dsnnml.training.parquet_data import ParquetDataConfig
from dsnnml.training.trainer import TrainerConfig

logger = logging.getLogger(__name__)

# 已支持的主模型架构（Phase 2 零维黑匣 LSTM）
_SUPPORTED_ARCHITECTURES = {"LSTMBlackbox"}
# 已支持的辅助模型架构（Phase 3 进气畸变拓扑代理）
_SUPPORTED_AUX_ARCHITECTURES = {"GNNTopologyModel"}

# 零维黑匣已实现的约束方程；未列出的方程跳过并告警
_KNOWN_EQUATIONS = {
    "temperature_bound",
    "thrust_monotonicity",
    "mass_conservation",
    "sfc_consistency",
    "energy_conservation",
}


def _var_names(io_spec) -> _typing.List[str]:
    return [v.name for v in io_spec.variables]


def build_model(cfg: TrainingConfig, stats: _typing.Union[dict, None] = None) -> LSTMBlackbox:
    """
    从 TrainingConfig.model.primary 实例化 LSTMBlackbox。

    stats: 可选归一化统计量 dict（input_mean/std、output_mean/std），来自
    model.compute_normalization_stats(train_loader)。首次建模传 None（用于算统计量），
    拿到统计量后再 build 一次写回。
    """
    primary = cfg.model.primary
    if primary.architecture not in _SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"暂不支持的架构: {primary.architecture}（当前支持 {sorted(_SUPPORTED_ARCHITECTURES)}）"
        )

    in_vars = _var_names(primary.input_spec)
    out_vars = _var_names(primary.output_spec)
    c = primary.config or {}

    if "component_definition" in c:
        from dsnnml.domain.lstm_architecture import lstm_definition_for_parameters
        from dsnnml.models.lstm_designed import build_designed_lstm

        if cfg.model.pinn is not None:
            from dsnnml.training.constraint_registry import build_candidate_blackbox_constraints

            # Direct configuration users must meet the same fixed-rule contract
            # as graph admission; never fall back to warning-only physics.
            build_candidate_blackbox_constraints(cfg.model.pinn, input_variables=in_vars, output_variables=out_vars)
        definition = lstm_definition_for_parameters(dict(c, input_variables=in_vars, output_variables=out_vars))
        return build_designed_lstm(definition, input_variables=in_vars, output_variables=out_vars,
                                   seq_len=c.get("seq_len", 200), statistics=stats)

    lstm_cfg = LSTMBlackboxConfig(
        input_dim=len(in_vars),
        output_dim=len(out_vars),
        input_variables=in_vars,
        output_variables=out_vars,
        hidden_dims=list(c.get("hidden_dims", [256, 128, 64])),
        attention_heads=int(c.get("attention_heads", 4)),
        seq_len=int(c.get("seq_len", 200)),
        dropout=float(c.get("dropout", 0.1)),
        **(stats or {}),
    )
    return LSTMBlackbox(lstm_cfg)


def build_constraints(cfg: TrainingConfig) -> _typing.Tuple[_typing.List[PhysicalConstraint], _typing.List[str]]:
    """
    从 model.pinn.equations 构造约束列表。

    返回 (constraints, warnings)。变量名 → 列索引通过 input_spec / output_spec
    反查，缺失变量或未知方程记入 warnings 并跳过（不抛异常，保证可降级训练）。
    """
    warnings: _typing.List[str] = []
    pinn = cfg.model.pinn
    if pinn is None or not pinn.enabled or not pinn.equations:
        return [], warnings

    in_vars = _var_names(cfg.model.primary.input_spec)
    out_vars = _var_names(cfg.model.primary.output_spec)

    def in_idx(name: str) -> _typing.Union[int, None]:
        return in_vars.index(name) if name in in_vars else None

    def out_idx(name: str) -> _typing.Union[int, None]:
        return out_vars.index(name) if name in out_vars else None

    constraints: _typing.List[PhysicalConstraint] = []
    for eq in pinn.equations:
        if eq not in _KNOWN_EQUATIONS:
            warnings.append(f"方程 '{eq}' 在零维黑匣暂无对应约束实现，已跳过")
            continue

        if eq == "temperature_bound":
            t4, t3 = out_idx("T4"), in_idx("T3")
            if t4 is None or t3 is None:
                warnings.append("temperature_bound 需要输出 T4 与输入 T3，缺失，已跳过")
                continue
            constraints.append(TemperatureBoundConstraint(T4_idx=t4, T3_idx=t3))

        elif eq == "thrust_monotonicity":
            f, wf = out_idx("F"), in_idx("Wf")
            if f is None or wf is None:
                warnings.append("thrust_monotonicity 需要输出 F 与输入 Wf，缺失，已跳过")
                continue
            constraints.append(ThrustMonotonicityConstraint(F_idx=f, Wf_idx=wf))

        elif eq == "mass_conservation":
            wf = in_idx("Wf")
            if wf is None:
                warnings.append("mass_conservation 需要输入 Wf，缺失，已跳过")
                continue
            constraints.append(MassConservationConstraint(Wf_idx=wf))

        elif eq == "sfc_consistency":
            f, sfc, wf = out_idx("F"), out_idx("SFC"), in_idx("Wf")
            if f is None or sfc is None or wf is None:
                warnings.append("sfc_consistency 需要输出 F/SFC 与输入 Wf，缺失，已跳过")
                continue
            constraints.append(SFCConsistencyConstraint(F_idx=f, SFC_idx=sfc, Wf_idx=wf))

        elif eq == "energy_conservation":
            t4, t3, wf = out_idx("T4"), in_idx("T3"), in_idx("Wf")
            if t4 is None or t3 is None:
                warnings.append("energy_conservation 需要输出 T4 与输入 T3，缺失，已跳过")
                continue
            # W_air（进口空气流量）可选：有则启用严格能量平衡，否则用隐含油气比物理带
            w_air = in_idx("W_air")
            constraints.append(
                EnergyBalanceConstraint(
                    T4_idx=t4,
                    T3_idx=t3,
                    Wf_idx=wf if wf is not None else 2,
                    W_air_idx=w_air,
                )
            )

    for w in warnings:
        logger.warning(w)
    return constraints, warnings


def build_auxiliary_model(cfg: TrainingConfig) -> _typing.Union[GNNTopologyModel, None]:
    """
    从 TrainingConfig.model.auxiliary 实例化 GNNTopologyModel（Phase 3 畸变拓扑代理）。

    无 auxiliary 段返回 None。拓扑/架构参数取自 auxiliary.config（缺省给合理默认）：
      n_rings / n_sectors（环面图分辨率，节点数 N=两者之积）、pod_modes（读出系数个数 r）、
      hidden_dim / n_layers / dropout / field_dim（默认 = N）。
    cond_dim 取自 input_spec 变量数。注意：图分辨率 N 与重建场维 field_dim 解耦——
    GNN 在 N 个节点上消息传递、读出 r 个 POD 系数，再由 POD.decode 还原到 field_dim。
    """
    aux = cfg.model.auxiliary
    if aux is None:
        return None
    if aux.architecture not in _SUPPORTED_AUX_ARCHITECTURES:
        raise ValueError(
            f"暂不支持的辅助架构: {aux.architecture}"
            f"（当前支持 {sorted(_SUPPORTED_AUX_ARCHITECTURES)}）"
        )
    c = aux.config or {}
    cond_vars = _var_names(aux.input_spec)
    gnn_cfg = GNNTopologyConfig(
        n_rings=int(c.get("n_rings", 8)),
        n_sectors=int(c.get("n_sectors", 24)),
        cond_dim=len(cond_vars),
        pod_modes=int(c.get("pod_modes", 12)),
        field_dim=c.get("field_dim"),  # None → 默认 = N
        input_variables=cond_vars,
        output_variables=_var_names(aux.output_spec),
        hidden_dim=int(c.get("hidden_dim", 64)),
        n_layers=int(c.get("n_layers", 3)),
        dropout=float(c.get("dropout", 0.1)),
        aggregator=str(c.get("aggregator", "sage")),
        n_heads=int(c.get("n_heads", 8)),
        attn_leaky_slope=float(c.get("attn_leaky_slope", 0.2)),
    )
    return GNNTopologyModel(gnn_cfg)


def build_pod_reducer(
    snapshots: torch.Tensor,
    cfg: _typing.Union[TrainingConfig, None] = None,
    *,
    n_modes: _typing.Union[int, None] = None,
    energy_threshold: float = 0.99,
) -> _typing.Tuple[PODReducer, PODFitReport]:
    """
    从畸变场快照拟合 PODReducer。

    snapshots: (N_snap, D) 全场样本。cfg 可选——若带 auxiliary，则把其 output_spec
    变量名作为场变量元数据写入 PODReducerConfig（便于模型卡片记录）。
    """
    field_vars: _typing.Union[_typing.List[str], None] = None
    if cfg is not None and cfg.model.auxiliary is not None:
        field_vars = _var_names(cfg.model.auxiliary.output_spec)
    return PODReducer.fit(
        snapshots,
        n_modes=n_modes,
        energy_threshold=energy_threshold,
        field_variables=field_vars,
    )


def build_distortion_surrogate(
    cfg: TrainingConfig,
    snapshots: torch.Tensor,
    *,
    n_modes: _typing.Union[int, None] = None,
    energy_threshold: float = 0.99,
) -> _typing.Tuple[GNNTopologyModel, PODReducer, PODFitReport]:
    """
    一站式装配畸变拓扑代理：拟合 POD → 按真实模态数/场维构建 GNN → 挂载 POD。

    返回 (已挂载 POD 的 GNNTopologyModel, PODReducer, PODFitReport)。GNN 的
    pod_modes 与 field_dim 强制对齐 POD 拟合结果（而非配置里的占位值），保证
    attach_pod 维度自洽；其余拓扑/架构参数仍取自 auxiliary.config。
    """
    if cfg.model.auxiliary is None:
        raise ValueError("配置缺少 model.auxiliary，无法装配畸变代理")
    reducer, report = build_pod_reducer(
        snapshots, cfg, n_modes=n_modes, energy_threshold=energy_threshold
    )
    gnn = build_distortion_model(cfg, reducer, report)
    return gnn, reducer, report


def build_distortion_model(
    cfg: TrainingConfig,
    reducer: PODReducer,
    report: PODFitReport,
) -> GNNTopologyModel:
    """Rebuild the typed GNN stage from a verified POD state."""
    if cfg.model.auxiliary is None:
        raise ValueError("配置缺少 model.auxiliary，无法装配畸变代理")
    aux = cfg.model.auxiliary
    c = aux.config or {}
    cond_vars = _var_names(aux.input_spec)
    gnn_cfg = GNNTopologyConfig(
        n_rings=int(c.get("n_rings", 8)),
        n_sectors=int(c.get("n_sectors", 24)),
        cond_dim=len(cond_vars),
        pod_modes=report.n_modes,  # 对齐 POD 真实模态数
        field_dim=report.field_dim,  # 对齐 POD 场维
        input_variables=cond_vars,
        output_variables=_var_names(aux.output_spec),
        hidden_dim=int(c.get("hidden_dim", 64)),
        n_layers=int(c.get("n_layers", 3)),
        dropout=float(c.get("dropout", 0.1)),
        aggregator=str(c.get("aggregator", "sage")),
        n_heads=int(c.get("n_heads", 8)),
        attn_leaky_slope=float(c.get("attn_leaky_slope", 0.2)),
    )
    return GNNTopologyModel(gnn_cfg).attach_pod(reducer)


def build_parquet_config(cfg: TrainingConfig) -> ParquetDataConfig:
    """
    从 TrainingConfig.data_pipeline 装配真实数据加载配置（里程碑4）。

    映射：reader.source_path / variable_mapping、windower.seq_len / stride、
    dataset_splitter 三段比例、training.batch_size，输入/输出变量取自 model.primary。
    """
    dp = cfg.data_pipeline
    splitter = dp.dataset_splitter
    return ParquetDataConfig(
        source_path=dp.reader.source_path,
        seq_len=dp.windower.seq_len,
        stride=dp.windower.stride,
        batch_size=cfg.training.batch_size,
        variable_mapping=dict(dp.reader.variable_mapping),
        input_variables=_var_names(cfg.model.primary.input_spec),
        output_variables=_var_names(cfg.model.primary.output_spec),
        train_ratio=splitter.train_ratio,
        val_ratio=splitter.val_ratio,
        test_ratio=splitter.test_ratio,
    )


def validate_parquet_from_config(cfg: TrainingConfig, **kw):
    """用训练同款配置一键体检真实 Parquet（里程碑4 联调验收）。

    桥接 `build_parquet_config` → `validate_parquet_source`，保证体检用的
    source/mapping/seq_len/stride/三段比例与训练**完全一致**：预检 ok ⇔ 训练能装载。
    额外关键字（time_column/expected_dt/dt_tol/boundaries/max_files）透传给校验器。
    """
    from dsnnml.training.parquet_validate import validate_parquet_source

    return validate_parquet_source(build_parquet_config(cfg), **kw)


def build_trainer_config(cfg: TrainingConfig, device: str = "cpu") -> TrainerConfig:
    """从 TrainingConfig.training 映射到 Trainer 用的 TrainerConfig。"""
    tr = cfg.training
    out_vars = _var_names(cfg.model.primary.output_spec)
    return TrainerConfig(
        epochs=tr.epochs,
        lr=tr.lr,
        optimizer=tr.optimizer,
        lr_scheduler=tr.lr_scheduler.type if tr.lr_scheduler else "cosine",
        early_stopping_patience=tr.early_stopping.patience,
        early_stopping_min_delta=tr.early_stopping.min_delta,
        checkpoint_dir=tr.checkpoint_dir,
        device=device,
        output_variables=out_vars,
    )
