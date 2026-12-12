# dsnnml/training/parquet_validate.py
"""真实数据接入前的 Parquet 预检（里程碑4 联调一键体检）。

`make_parquet_loaders` 只在读取/窗口化时遇到致命问题才抛异常，且报错分散、信息有限。
真实传感器数据常见的「列名对不上 / 量纲离谱 / 采样率不均 / 段长不够 / NaN 掉点」等问题
应在**喂进训练前**一次性查清，给出结构化报告，而非训练跑到一半才崩。

本模块用**与训练完全相同的 `ParquetDataConfig`** 体检数据源（同一份 source_path /
variable_mapping / seq_len / stride / 三段比例），因此「预检通过」即「训练能正常装载」。
后端交付真实 Parquet 后，把路径塞进配置跑一次 `validate_parquet_source` 即可联调验收。

体检项（分 issue=阻塞 / warning=非阻塞）。每条问题同时带**两层质量分类**（前端按
分类分 tab 展示）：`data_quality`=数据本身质量（与训练无关，入库时即可查）；
`training_fit`=面向下一步训练的适配检查（绑定科目/训练配置才有意义）：
  1. 文件存在且非空目录                                          (issue,   data_quality)
  2. 映射后输入/输出规范列齐全                                    (issue,   training_fit)
  3. 必需列为数值 dtype                                          (issue,   data_quality)
  4. 必需列无 NaN/Inf（传感器掉点）                              (issue,   data_quality)
  5. 三段切分后各段可出窗口数；全为 0 → issue，部分为 0 → warning (training_fit)
  6. 必需列零方差（死传感器/常量占位）                            (warning, data_quality)
  7. [可选] time_column 单调递增且采样间隔近似均匀（采样率校验）  (issue/warning, data_quality)
  8. [可选] 物理边界 boundaries 越界比例（量纲/单位校验）         (warning, data_quality)
"""

from __future__ import annotations

import logging
import typing as _typing
from dataclasses import dataclass, field
from pathlib import Path

from dsnnml.training.parquet_data import ParquetDataConfig, _list_parquet_files

logger = logging.getLogger(__name__)


# 两层质量分类（问题条目的 category 取值）
CATEGORY_DATA_QUALITY = "data_quality"    # 数据本身质量：与训练无关，入库时即可查
CATEGORY_TRAINING_FIT = "training_fit"    # 训练适配：绑定科目/训练配置才有意义


@dataclass
class FileReport:
    """单个 Parquet 文件的体检结果。

    `issues`/`warnings` 保持纯文本列表（向后兼容既有消费方）；
    `issue_tags`/`warning_tags` 为逐条平行的分类标签（data_quality | training_fit）。
    """
    path: str
    rows: int = 0
    windows: _typing.Dict[str, int] = field(default_factory=dict)   # tr/va/te 段可出窗口数
    issues: _typing.List[str] = field(default_factory=list)         # 阻塞问题
    warnings: _typing.List[str] = field(default_factory=list)       # 非阻塞问题
    issue_tags: _typing.List[str] = field(default_factory=list)     # 与 issues 平行
    warning_tags: _typing.List[str] = field(default_factory=list)   # 与 warnings 平行

    def add_issue(self, msg: str, category: str) -> None:
        self.issues.append(msg)
        self.issue_tags.append(category)

    def add_warning(self, msg: str, category: str) -> None:
        self.warnings.append(msg)
        self.warning_tags.append(category)

    @property
    def ok(self) -> bool:
        return not self.issues


@dataclass
class ParquetValidationReport:
    """数据源整体体检报告。`ok` 为 True 即可放心喂进训练。"""
    source_path: str
    ok: bool = True
    files: _typing.List[FileReport] = field(default_factory=list)
    errors: _typing.List[str] = field(default_factory=list)         # 源级（如目录不存在）
    summary: dict = field(default_factory=dict)

    def format(self) -> str:
        """人类可读的体检摘要，便于联调时直接打印。"""
        lines = [f"Parquet 预检: {self.source_path}  →  {'✓ 通过' if self.ok else '✗ 不通过'}"]
        for e in self.errors:
            lines.append(f"  [源错误] {e}")
        for fr in self.files:
            mark = "✓" if fr.ok else "✗"
            w = fr.windows
            lines.append(
                f"  {mark} {Path(fr.path).name}: rows={fr.rows} "
                f"windows(tr/va/te)={w.get('tr', 0)}/{w.get('va', 0)}/{w.get('te', 0)}"
            )
            for it, tag in zip(fr.issues, fr.issue_tags):
                lines.append(f"      [issue·{tag}]   {it}")
            for wn, tag in zip(fr.warnings, fr.warning_tags):
                lines.append(f"      [warning·{tag}] {wn}")
        if self.summary:
            lines.append(f"  汇总: {self.summary}")
        return "\n".join(lines)


def _n_windows(seg_len: int, seq_len: int, stride: int) -> int:
    """一段长度 seg_len 在 (seq_len, stride) 下能出多少窗口。"""
    if seg_len < seq_len:
        return 0
    return (seg_len - seq_len) // stride + 1


def validate_parquet_source(
    cfg: ParquetDataConfig,
    *,
    time_column: _typing.Union[str, None] = None,
    expected_dt: _typing.Union[float, None] = None,
    dt_tol: float = 0.05,
    boundaries: _typing.Union[_typing.Dict[str, _typing.Tuple[float, float]], None] = None,
    max_files: _typing.Union[int, None] = None,
) -> ParquetValidationReport:
    """用训练同款配置体检数据源，返回结构化报告（不抛异常，问题写进 report）。

    参数
    ----
    cfg            : 训练将使用的 ParquetDataConfig（source/mapping/seq_len/stride/比例）。
    time_column    : 若给定（原始列名，映射前），校验其单调递增 + 采样间隔均匀。
    expected_dt    : 期望采样间隔（与 time_column 同单位，如 1e-3 秒）；给定则核对均值。
    dt_tol         : 采样间隔相对容差（默认 5%）。
    boundaries     : {规范变量名: (lo, hi)} 物理边界，越界比例 >1% 记 warning。
    max_files      : 仅体检前 N 个文件（大目录抽检），None=全检。
    """
    import numpy as np
    import pandas as pd

    report = ParquetValidationReport(source_path=cfg.source_path)

    # ── 1. 源存在性 ───────────────────────────────────────────────
    try:
        files = _list_parquet_files(cfg.source_path)
    except FileNotFoundError as e:
        report.ok = False
        report.errors.append(str(e))
        return report

    if max_files is not None:
        files = files[:max_files]

    req_cols = list(cfg.input_variables) + list(cfg.output_variables)
    total_rows = 0
    total_windows = {"tr": 0, "va": 0, "te": 0}

    for f in files:
        fr = FileReport(path=str(f))
        try:
            df = pd.read_parquet(f)
        except Exception as e:                                  # noqa: BLE001
            fr.add_issue(f"读取失败: {e}", CATEGORY_DATA_QUALITY)
            report.files.append(fr)
            continue

        raw_cols = list(df.columns)
        if cfg.variable_mapping:
            df = df.rename(columns=cfg.variable_mapping)

        fr.rows = int(df.shape[0])
        total_rows += fr.rows

        # ── 2. 列齐全 ─────────────────────────────────────────────
        missing = [c for c in req_cols if c not in df.columns]
        if missing:
            fr.add_issue(
                f"缺少列 {missing}（映射后列: {list(df.columns)}；原始列: {raw_cols}）",
                CATEGORY_TRAINING_FIT,
            )
            report.files.append(fr)
            continue  # 列都不全，后续逐列检查无意义

        # ── 3/4/6. 逐列：数值 dtype / NaN-Inf / 零方差 ─────────────
        for c in req_cols:
            col = df[c]
            if not pd.api.types.is_numeric_dtype(col):
                fr.add_issue(f"列 {c} 非数值 dtype={col.dtype}", CATEGORY_DATA_QUALITY)
                continue
            arr = col.to_numpy(dtype="float64", copy=False)
            n_nan = int(np.isnan(arr).sum())
            n_inf = int(np.isinf(arr).sum())
            if n_nan or n_inf:
                fr.add_issue(f"列 {c} 含 NaN×{n_nan} / Inf×{n_inf}",
                             CATEGORY_DATA_QUALITY)
            elif fr.rows > 1 and float(np.nanstd(arr)) == 0.0:
                fr.add_warning(f"列 {c} 零方差（疑似死传感器/常量占位）",
                               CATEGORY_DATA_QUALITY)

            # ── 8. 物理边界（量纲/单位） ───────────────────────────
            if boundaries and c in boundaries and n_nan == 0 and n_inf == 0:
                lo, hi = boundaries[c]
                oob = int(((arr < lo) | (arr > hi)).sum())
                if oob and fr.rows:
                    frac = oob / fr.rows
                    if frac > 0.01:
                        fr.add_warning(
                            f"列 {c} 越界 {oob}/{fr.rows} ({frac:.1%}) 超出 [{lo}, {hi}]"
                            f"（量纲/单位可疑）",
                            CATEGORY_DATA_QUALITY,
                        )

        # ── 5. 三段窗口数（防泄露切分口径，与加载器一致） ─────────
        T = fr.rows
        n_train = int(T * cfg.train_ratio)
        n_val = int(T * cfg.val_ratio)
        seg_len = {
            "tr": n_train,
            "va": (n_train + n_val) - n_train,
            "te": T - (n_train + n_val),
        }
        for tag, sl in seg_len.items():
            nw = _n_windows(sl, cfg.seq_len, cfg.stride)
            fr.windows[tag] = nw
            total_windows[tag] += nw
        if sum(fr.windows.values()) == 0:
            fr.add_issue(
                f"任何段都出不了窗口（rows={T} < 各段 seq_len={cfg.seq_len}）",
                CATEGORY_TRAINING_FIT,
            )
        else:
            for tag in ("tr", "va", "te"):
                if fr.windows[tag] == 0:
                    fr.add_warning(
                        f"{tag} 段无窗口（段长 {seg_len[tag]} < seq_len {cfg.seq_len}）",
                        CATEGORY_TRAINING_FIT,
                    )

        # ── 7. 采样率（time_column 单调 + 间隔均匀） ───────────────
        # rename 不丢列，故时间列映射后名为 mapping.get(time_column, time_column)。
        if time_column is not None:
            tname = cfg.variable_mapping.get(time_column, time_column)
            if tname not in df.columns:
                fr.add_warning(f"time_column {time_column} 不存在，跳过采样率校验",
                               CATEGORY_DATA_QUALITY)
            elif not pd.api.types.is_numeric_dtype(df[tname]):
                fr.add_warning(f"time_column {time_column} 非数值，跳过采样率校验",
                               CATEGORY_DATA_QUALITY)
            else:
                tvals = df[tname].to_numpy(dtype="float64", copy=False)
                if tvals.size >= 2:
                    dt = np.diff(tvals)
                    if not (dt > 0).all():
                        fr.add_issue("time_column 非严格递增（时间轴乱序/重复）",
                                     CATEGORY_DATA_QUALITY)
                    else:
                        dt_mean = float(dt.mean())
                        dt_jitter = float(dt.std() / dt_mean) if dt_mean else 0.0
                        if dt_jitter > dt_tol:
                            fr.add_warning(
                                f"采样间隔抖动 {dt_jitter:.1%} > {dt_tol:.0%}"
                                f"（dt 均值={dt_mean:.4g}）",
                                CATEGORY_DATA_QUALITY,
                            )
                        if expected_dt is not None and dt_mean:
                            rel = abs(dt_mean - expected_dt) / expected_dt
                            if rel > dt_tol:
                                fr.add_warning(
                                    f"采样间隔均值 {dt_mean:.4g} 偏离期望 {expected_dt:.4g}"
                                    f" ({rel:.1%})",
                                    CATEGORY_DATA_QUALITY,
                                )

        report.files.append(fr)

    # ── 汇总 ──────────────────────────────────────────────────────
    report.ok = (not report.errors) and all(fr.ok for fr in report.files) \
        and len(report.files) > 0
    by_category = {CATEGORY_DATA_QUALITY: 0, CATEGORY_TRAINING_FIT: 0}
    for fr in report.files:
        for tag in fr.issue_tags + fr.warning_tags:
            by_category[tag] += 1
    report.summary = {
        "n_files": len(report.files),
        "total_rows": total_rows,
        "total_windows": dict(total_windows),
        "n_issue_files": sum(1 for fr in report.files if not fr.ok),
        "n_by_category": by_category,
    }
    return report
