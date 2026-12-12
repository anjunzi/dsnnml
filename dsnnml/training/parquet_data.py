# dsnnml/training/parquet_data.py
"""
真实数据接入（Phase 2 里程碑 4）—— Parquet 时序数据加载器。

与 MockLoader 对外契约一致：返回 (train, val, test) 三个 DataLoader，每个 batch
产出 (x, y)，x: (B, seq_len, n_in)、y: (B, seq_len, n_out)，物理量纲（归一化由模型
内置 buffer 负责，统计量训练前从 train_loader 计算）。这样 MockLoader → ParquetLoader
可直接平替，训练脚本无需改动。

数据管线（对齐 TrainingConfig 快照的 data_pipeline 字段）：
  reader.source_path        → 单个 .parquet 文件 / 目录（目录下所有 .parquet）
  reader.variable_mapping   → 原始列名 → 规范变量名（如 Fn→F、n1_rpm→N1）
  windower.seq_len / stride → 滑窗长度 / 步长
  dataset_splitter.ratios   → temporal 三段切分比例

★ 防数据泄露（强制 temporal 切分）：
  滑窗会让相邻窗口重叠，若先窗后切，train/val/test 在边界处共享时刻 → 泄露。
  本加载器**先在时间轴上按比例切成 3 段连续区间，再在每段内部各自滑窗**，
  保证没有任何窗口跨越切分边界。多文件时每个文件视为一段独立试验轨迹，
  窗口不跨文件，各文件的 3 段分别汇入对应池。
"""

from __future__ import annotations

import logging
import typing as _typing
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from dsnnml.training.data import INPUT_VARIABLES, OUTPUT_VARIABLES

logger = logging.getLogger(__name__)


@dataclass
class ParquetDataConfig:
    source_path: str                       # .parquet 文件或目录
    seq_len: int = 64
    stride: int = 1                        # 滑窗步长（=seq_len 则窗口不重叠）
    batch_size: int = 64
    variable_mapping: _typing.Dict[str, str] = field(default_factory=dict)
    input_variables: _typing.List[str] = field(default_factory=lambda: list(INPUT_VARIABLES))
    output_variables: _typing.List[str] = field(default_factory=lambda: list(OUTPUT_VARIABLES))
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15


def _list_parquet_files(source: _typing.Union[str, Path]) -> _typing.List[Path]:
    p = Path(source)
    if p.is_dir():
        files = sorted(p.glob("*.parquet"))
        if not files:
            raise FileNotFoundError(f"目录下无 .parquet 文件: {p}")
        return files
    if p.is_file():
        return [p]
    raise FileNotFoundError(f"数据源不存在: {p}")


def _window(arr: torch.Tensor, seq_len: int, stride: int) -> torch.Tensor:
    """
    把 (T, D) 沿时间轴滑窗为 (num_windows, seq_len, D)。
    T < seq_len 时返回空张量 (0, seq_len, D)。
    """
    T, D = arr.shape
    if T < seq_len:
        return arr.new_zeros((0, seq_len, D))
    # unfold 在时间维生成重叠窗口，零拷贝视图
    windows = arr.unfold(0, seq_len, stride)        # (num, D, seq_len)
    return windows.permute(0, 2, 1).contiguous()    # (num, seq_len, D)


def _read_one(
    path: Path,
    variable_mapping: _typing.Dict[str, str],
    in_vars: _typing.List[str],
    out_vars: _typing.List[str],
) -> _typing.Tuple[torch.Tensor, torch.Tensor]:
    """读一个 parquet → (X_rows, Y_rows)，按时间顺序的逐行物理量。"""
    import pandas as pd

    df = pd.read_parquet(path)
    if variable_mapping:
        df = df.rename(columns=variable_mapping)

    missing = [c for c in in_vars + out_vars if c not in df.columns]
    if missing:
        raise KeyError(
            f"{path.name} 缺少列 {missing}（映射后列: {list(df.columns)}）"
        )

    x = torch.tensor(df[in_vars].to_numpy(), dtype=torch.float32)
    y = torch.tensor(df[out_vars].to_numpy(), dtype=torch.float32)
    # Validate all selected rows, including tails omitted by windowing. Checking
    # after conversion also rejects otherwise finite values that overflow float32.
    if not torch.isfinite(x).all().item() or not torch.isfinite(y).all().item():
        raise ValueError(f"{path.name}: selected input/output values must be finite float32")
    return x, y


def make_parquet_dataset(
    cfg: ParquetDataConfig,
) -> _typing.Tuple[_typing.Tuple[torch.Tensor, torch.Tensor], _typing.Tuple[torch.Tensor, torch.Tensor], _typing.Tuple[torch.Tensor, torch.Tensor]]:
    """
    读取并窗口化为三段 (X, Y)。返回 ((Xtr,Ytr),(Xva,Yva),(Xte,Yte))，
    每个 X: (num_windows, seq_len, n_in)、Y: (..., n_out)。
    """
    files = _list_parquet_files(cfg.source_path)
    pools: _typing.Dict[str, _typing.List[torch.Tensor]] = {
        "Xtr": [], "Ytr": [], "Xva": [], "Yva": [], "Xte": [], "Yte": []
    }

    for f in files:
        x_rows, y_rows = _read_one(
            f, cfg.variable_mapping, cfg.input_variables, cfg.output_variables
        )
        T = x_rows.shape[0]
        n_train = int(T * cfg.train_ratio)
        n_val = int(T * cfg.val_ratio)
        bounds = {
            "tr": (0, n_train),
            "va": (n_train, n_train + n_val),
            "te": (n_train + n_val, T),
        }
        for tag, (lo, hi) in bounds.items():
            xw = _window(x_rows[lo:hi], cfg.seq_len, cfg.stride)
            yw = _window(y_rows[lo:hi], cfg.seq_len, cfg.stride)
            if xw.shape[0] == 0:
                logger.warning(
                    f"{f.name} 的 {tag} 段长度 {hi - lo} < seq_len {cfg.seq_len}，"
                    f"无可用窗口"
                )
                continue
            pools[f"X{tag}"].append(xw)
            pools[f"Y{tag}"].append(yw)

    def _cat(key_x: str, key_y: str, n_in: int, n_out: int):
        if pools[key_x]:
            return torch.cat(pools[key_x]), torch.cat(pools[key_y])
        return (
            torch.zeros((0, cfg.seq_len, n_in)),
            torch.zeros((0, cfg.seq_len, n_out)),
        )

    n_in, n_out = len(cfg.input_variables), len(cfg.output_variables)
    return (
        _cat("Xtr", "Ytr", n_in, n_out),
        _cat("Xva", "Yva", n_in, n_out),
        _cat("Xte", "Yte", n_in, n_out),
    )


def make_parquet_loaders(
    cfg: ParquetDataConfig,
) -> _typing.Tuple[DataLoader, DataLoader, DataLoader]:
    """返回 (train, val, test) DataLoader，与 make_mock_loaders 同契约。"""
    (xtr, ytr), (xva, yva), (xte, yte) = make_parquet_dataset(cfg)
    logger.info(
        f"Parquet 窗口数: train={xtr.shape[0]} val={xva.shape[0]} test={xte.shape[0]} "
        f"(seq_len={cfg.seq_len}, stride={cfg.stride})"
    )
    return (
        DataLoader(TensorDataset(xtr, ytr), batch_size=cfg.batch_size, shuffle=True),
        DataLoader(TensorDataset(xva, yva), batch_size=cfg.batch_size, shuffle=False),
        DataLoader(TensorDataset(xte, yte), batch_size=cfg.batch_size, shuffle=False),
    )
