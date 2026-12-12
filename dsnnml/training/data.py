# dsnnml/training/data.py
"""
稳态合成数据（MockLoader）—— Phase 2 里程碑 1 用。

目的：在真实数据接入前，用一个**确定性、可学习**的映射 y=f(x) 造稳态工况数据，
验证训练骨架能把 LSTMBlackbox 训到稳态 R² > 0.98。

稳态语义：每个样本是一段 (seq_len, input_dim) 序列，序列内输入在某个工况点附近
微小波动（近似定常），目标按逐时刻 x 的确定性函数计算 + 极小噪声。

切分遵循 temporal 强制约束：按样本顺序切，不随机洗牌。
"""

from __future__ import annotations

import typing as _typing
from dataclasses import dataclass, field

import torch
from torch.utils.data import DataLoader, TensorDataset

INPUT_VARIABLES = ["N1", "N2", "Wf", "P3", "T3", "P_inlet", "T_inlet"]
OUTPUT_VARIABLES = ["F", "SFC", "T4"]

# 输入变量的物理范围（lo, hi）
_RANGES: _typing.Dict[str, _typing.Tuple[float, float]] = {
    "N1":      (6000.0, 10000.0),   # rpm
    "N2":      (10000.0, 15000.0),  # rpm
    "Wf":      (0.5, 2.5),          # kg/s
    "P3":      (1.0e6, 2.5e6),      # Pa
    "T3":      (600.0, 900.0),      # K
    "P_inlet": (5.0e4, 1.0e5),      # Pa
    "T_inlet": (220.0, 300.0),      # K
}


@dataclass
class MockDataConfig:
    n_samples: int = 2000
    seq_len: int = 32
    batch_size: int = 64
    fluctuation: float = 0.002   # 序列内工况波动幅度（占范围比例），体现"稳态"
    noise: float = 0.01          # 输出噪声（占各输出标准差比例），决定 R² 上限
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42
    input_variables: _typing.List[str] = field(default_factory=lambda: list(INPUT_VARIABLES))
    output_variables: _typing.List[str] = field(default_factory=lambda: list(OUTPUT_VARIABLES))


def _normalize_to_unit(x: torch.Tensor) -> torch.Tensor:
    """把物理量逐变量归一化到 [0,1]，用于构造尺度无关的映射系数"""
    lo = torch.tensor([_RANGES[v][0] for v in INPUT_VARIABLES])
    hi = torch.tensor([_RANGES[v][1] for v in INPUT_VARIABLES])
    return (x - lo) / (hi - lo)


def _steady_outputs(x: torch.Tensor) -> torch.Tensor:
    """
    确定性发动机稳态映射 f(x)，逐时刻逐样本计算。

    x: (..., 7) 物理量纲输入
    返回: (..., 3) [F, SFC, T4]，满足基本物理关系（T4 > T3、SFC = Wf/F）。
    """
    u = _normalize_to_unit(x)
    u_N1, u_N2, u_Wf = u[..., 0], u[..., 1], u[..., 2]
    u_Pin = u[..., 5]
    T3 = x[..., 4]
    Wf = x[..., 2]

    # 净推力：随燃油/转速/进口压力单调增 + 轻度交叉非线性
    F = 1.0e4 + 9.0e4 * (
        0.40 * u_Wf + 0.25 * u_N1 + 0.20 * u_N2 + 0.15 * u_Pin + 0.10 * u_Wf * u_N1
    )
    # 涡轮前温度：恒高于压气机出口温度 T3（保证物理边界）
    T4 = T3 + 200.0 + 500.0 * u_Wf + 100.0 * u_N2
    # 单位耗油率：燃油流量 / 推力
    SFC = Wf / F

    return torch.stack([F, SFC, T4], dim=-1)


def make_mock_dataset(cfg: MockDataConfig) -> _typing.Tuple[torch.Tensor, torch.Tensor]:
    """
    生成全量 (X, Y)。
    X: (n_samples, seq_len, 7)
    Y: (n_samples, seq_len, 3)
    """
    g = torch.Generator().manual_seed(cfg.seed)

    lo = torch.tensor([_RANGES[v][0] for v in INPUT_VARIABLES])
    hi = torch.tensor([_RANGES[v][1] for v in INPUT_VARIABLES])
    span = hi - lo

    # 每个样本一个稳态工况点
    base_u = torch.rand(cfg.n_samples, 7, generator=g)          # (N, 7) in [0,1]
    base_x = lo + base_u * span                                  # 物理量纲

    # 序列内微小波动（稳态）
    fluct = torch.randn(cfg.n_samples, cfg.seq_len, 7, generator=g)
    x = base_x[:, None, :] + fluct * (span * cfg.fluctuation)
    x = torch.maximum(x, lo)        # 不越下界（如 Wf 不为负）
    x = torch.minimum(x, hi)

    y = _steady_outputs(x)

    # 输出噪声：按各输出标准差比例加，决定 R² 上限（noise=0.01 → R²≈0.9999）
    y_std = y.reshape(-1, 3).std(dim=0)
    y = y + torch.randn(y.shape, generator=g) * (y_std * cfg.noise)

    return x.float(), y.float()


def _split_loaders(
    X: torch.Tensor, Y: torch.Tensor,
    train_ratio: float, val_ratio: float, batch_size: int,
) -> _typing.Tuple[DataLoader, DataLoader, DataLoader]:
    """temporal 切分 + 构造 DataLoader（稳态/过渡态共用）"""
    n = X.shape[0]
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    sl_train = slice(0, n_train)
    sl_val = slice(n_train, n_train + n_val)
    sl_test = slice(n_train + n_val, n)

    train_ds = TensorDataset(X[sl_train], Y[sl_train])
    val_ds = TensorDataset(X[sl_val], Y[sl_val])
    test_ds = TensorDataset(X[sl_test], Y[sl_test])

    # train 内部可洗牌（样本间独立），val/test 不洗
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False),
    )


def make_mock_loaders(
    cfg: _typing.Union[MockDataConfig, None] = None,
) -> _typing.Tuple[DataLoader, DataLoader, DataLoader]:
    """
    返回 (train_loader, val_loader, test_loader)。
    切分严格按样本顺序（temporal），不随机洗牌。
    """
    cfg = cfg or MockDataConfig()
    X, Y = make_mock_dataset(cfg)
    return _split_loaders(X, Y, cfg.train_ratio, cfg.val_ratio, cfg.batch_size)


# ════════════════════════════════════════════════════════════════════
# 过渡态合成数据（MockLoader）—— Phase 2 里程碑 2 用
# ════════════════════════════════════════════════════════════════════
"""
与稳态的本质区别：稳态每个样本是定常工况点附近的逐点无记忆映射 y=f(x)，
LSTM 不用记忆也能拟合；过渡态让工况点在序列内做**阶跃**，输出按**一阶惯性**
向瞬时平衡值 f(x_t) 弛豫，使 y_t 依赖整段历史 → 强制 LSTM 用上隐状态。

一阶弛豫：y_t = y_{t-1} + α·(f(x_t) - y_{t-1})，α = 1 - exp(-1/τ)。
各输出不同时间常数 τ（步）：F 响应快、T4 热惯性慢。τ→0 退化为稳态。

判别性：无记忆静态基线（直接预测 f(x_t)）在慢 τ 输出上 R² 明显更低，
LSTM 学到弛豫动态才能超过它 —— 这是"时序建模赚到信息"的证据。
"""


@dataclass
class TransientDataConfig:
    n_samples: int = 2000
    seq_len: int = 64
    batch_size: int = 64
    n_segments: int = 4          # 每条序列内的工况段数（阶跃次数 = n_segments-1）
    fluctuation: float = 0.002   # 段内微小波动（占范围比例）
    noise: float = 0.01          # 输出噪声（占各输出标准差比例）
    # 各输出一阶惯性时间常数（步），体现物理惯性差异
    tau_steps: _typing.Dict[str, float] = field(
        default_factory=lambda: {"F": 3.0, "SFC": 4.0, "T4": 12.0}
    )
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 7
    input_variables: _typing.List[str] = field(default_factory=lambda: list(INPUT_VARIABLES))
    output_variables: _typing.List[str] = field(default_factory=lambda: list(OUTPUT_VARIABLES))


def _segment_trajectory(
    n_samples: int, seq_len: int, n_segments: int, g: torch.Generator
) -> torch.Tensor:
    """
    构造分段恒定的工况轨迹（归一化 [0,1]）。
    每条序列均分为 n_segments 段，每段一个随机工况点 → 段间阶跃。
    返回 (n_samples, seq_len, 7)。
    """
    levels = torch.rand(n_samples, n_segments, 7, generator=g)   # 各段工况点
    seg_idx = (torch.arange(seq_len) * n_segments) // seq_len    # (seq_len,) 每步所属段
    return levels[:, seg_idx, :]                                  # (N, seq_len, 7)


def _first_order_lag(y_eq: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    """
    沿时间维做一阶惯性弛豫。
    y_eq: (N, seq_len, D) 瞬时平衡值；tau: (D,) 各输出时间常数（步）。
    """
    alpha = 1.0 - torch.exp(-1.0 / tau)            # (D,)
    y = torch.empty_like(y_eq)
    y[:, 0, :] = y_eq[:, 0, :]                      # 初值取首步平衡（假设起始已稳）
    for t in range(1, y_eq.shape[1]):
        y[:, t, :] = y[:, t - 1, :] + alpha * (y_eq[:, t, :] - y[:, t - 1, :])
    return y


def make_transient_dataset(
    cfg: TransientDataConfig,
) -> _typing.Tuple[torch.Tensor, torch.Tensor]:
    """
    生成全量过渡态 (X, Y)。
    X: (n_samples, seq_len, 7) 阶跃工况轨迹
    Y: (n_samples, seq_len, 3) 一阶弛豫后的输出（+噪声）
    """
    g = torch.Generator().manual_seed(cfg.seed)

    lo = torch.tensor([_RANGES[v][0] for v in INPUT_VARIABLES])
    hi = torch.tensor([_RANGES[v][1] for v in INPUT_VARIABLES])
    span = hi - lo

    base_u = _segment_trajectory(cfg.n_samples, cfg.seq_len, cfg.n_segments, g)
    base_x = lo + base_u * span

    fluct = torch.randn(cfg.n_samples, cfg.seq_len, 7, generator=g)
    x = base_x + fluct * (span * cfg.fluctuation)
    x = torch.maximum(x, lo)
    x = torch.minimum(x, hi)

    y_eq = _steady_outputs(x)                       # 瞬时平衡值
    tau = torch.tensor([cfg.tau_steps[v] for v in OUTPUT_VARIABLES])
    y = _first_order_lag(y_eq, tau)                 # 一阶弛豫

    y_std = y.reshape(-1, 3).std(dim=0)
    y = y + torch.randn(y.shape, generator=g) * (y_std * cfg.noise)

    return x.float(), y.float()


def make_transient_loaders(
    cfg: _typing.Union[TransientDataConfig, None] = None,
) -> _typing.Tuple[DataLoader, DataLoader, DataLoader]:
    """返回过渡态 (train, val, test) loaders，temporal 切分。"""
    cfg = cfg or TransientDataConfig()
    X, Y = make_transient_dataset(cfg)
    return _split_loaders(X, Y, cfg.train_ratio, cfg.val_ratio, cfg.batch_size)


def synth_trajectory_parquet(
    path,
    rows: int,
    n_segments: int = 50,
    seed: int = 3,
):
    """造一段连续时序轨迹并写为 Parquet（逐行物理量，列为规范变量名）。

    真实试验 Parquet 由后端交付前，用它合成与真实数据同列契约的数据：分段恒定工况点
    （段间阶跃）→ 一阶惯性弛豫 → 轻噪声。列含 INPUT_VARIABLES + OUTPUT_VARIABLES，
    可直接喂 ParquetLoader（先切分再滑窗，防泄露）。供脚本（train_from_parquet）与
    服务面（畸变双模型合并轨的主黑匣 LSTM 子轨）共用，避免重复实现。

    返回写入的 Path。
    """
    from pathlib import Path as _Path

    import pandas as pd

    path = _Path(path)
    g = torch.Generator().manual_seed(seed)
    lo = torch.tensor([_RANGES[v][0] for v in INPUT_VARIABLES])
    hi = torch.tensor([_RANGES[v][1] for v in INPUT_VARIABLES])
    span = hi - lo
    n_in = len(INPUT_VARIABLES)

    # 分段恒定工况点 → 段间阶跃（整条轨迹一个时间序列）
    levels = torch.rand(n_segments, n_in, generator=g)
    seg_idx = (torch.arange(rows) * n_segments) // rows
    base_x = lo + levels[seg_idx] * span
    fluct = torch.randn(rows, n_in, generator=g) * (span * 0.002)
    x = torch.minimum(torch.maximum(base_x + fluct, lo), hi)          # (rows, n_in)

    y_eq = _steady_outputs(x)                                         # (rows, n_out)
    tau = torch.tensor([2.0, 3.0, 10.0])                             # F/SFC/T4 惯性
    y = _first_order_lag(y_eq.unsqueeze(0), tau).squeeze(0)          # 一阶弛豫
    y = y + torch.randn(y.shape, generator=g) * (y.std(0) * 0.005)   # 轻噪声

    cols = {v: x[:, i].numpy() for i, v in enumerate(INPUT_VARIABLES)}
    cols.update({v: y[:, i].numpy() for i, v in enumerate(OUTPUT_VARIABLES)})
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cols).to_parquet(path)
    return path
