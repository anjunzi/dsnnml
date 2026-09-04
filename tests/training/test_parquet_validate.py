# tests/training/test_parquet_validate.py
"""真实数据接入前预检（validate_parquet_source）契约测试。

用合成 Parquet 覆盖「健康数据通过 + 每类问题被精确捕获」两面，作为后端交付真实
Parquet 时的一键验收依据：预检 ok=True ⇔ 训练能正常装载。
"""

import numpy as np
import pytest

from dsnnml.training.data import INPUT_VARIABLES, OUTPUT_VARIABLES
from dsnnml.training.parquet_data import ParquetDataConfig
from dsnnml.training.parquet_validate import (
    CATEGORY_DATA_QUALITY,
    CATEGORY_TRAINING_FIT,
    ParquetValidationReport,
    validate_parquet_source,
)

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")


def _write(path, T=300, *, rename=None, drop=None, extra=None, mutate=None):
    """造规范列名的健康 Parquet；可选改名/丢列/加列/逐列篡改注入问题。"""
    rng = np.random.default_rng(0)
    cols = {v: rng.random(T).astype("float32") for v in INPUT_VARIABLES}
    cols.update({v: rng.random(T).astype("float32") for v in OUTPUT_VARIABLES})
    if extra:
        cols.update(extra)
    df = pd.DataFrame(cols)
    if mutate:
        mutate(df)
    if rename:
        df = df.rename(columns=rename)
    if drop:
        df = df.drop(columns=drop)
    df.to_parquet(path)
    return path


def _cfg(source, **kw):
    kw.setdefault("seq_len", 16)
    kw.setdefault("stride", 8)
    return ParquetDataConfig(source_path=str(source), **kw)


class TestHealthyPasses:
    def test_clean_source_ok(self, tmp_path):
        f = _write(tmp_path / "run.parquet", T=300)
        rep = validate_parquet_source(_cfg(f))
        assert isinstance(rep, ParquetValidationReport)
        assert rep.ok is True
        assert rep.summary["n_files"] == 1
        assert rep.summary["total_rows"] == 300
        assert rep.summary["n_issue_files"] == 0
        assert sum(rep.summary["total_windows"].values()) > 0
        assert rep.files[0].ok

    def test_variable_mapping_resolves(self, tmp_path):
        f = _write(tmp_path / "run.parquet", T=200, rename={"N1": "n1_rpm", "F": "Fn"})
        rep = validate_parquet_source(
            _cfg(f, variable_mapping={"n1_rpm": "N1", "Fn": "F"})
        )
        assert rep.ok is True

    def test_multi_file_pooled(self, tmp_path):
        _write(tmp_path / "a.parquet", T=300)
        _write(tmp_path / "b.parquet", T=300)
        rep = validate_parquet_source(_cfg(tmp_path))
        assert rep.ok is True
        assert rep.summary["n_files"] == 2
        assert rep.summary["total_rows"] == 600

    def test_format_returns_text(self, tmp_path):
        f = _write(tmp_path / "run.parquet", T=300)
        rep = validate_parquet_source(_cfg(f))
        s = rep.format()
        assert "通过" in s and "run.parquet" in s


class TestColumnContract:
    def test_missing_column_is_issue(self, tmp_path):
        f = _write(tmp_path / "run.parquet", T=200, drop=["F"])
        rep = validate_parquet_source(_cfg(f))
        assert rep.ok is False
        assert any("缺少列" in i for i in rep.files[0].issues)

    def test_non_numeric_column_is_issue(self, tmp_path):
        def mutate(df):
            df["T3"] = ["x"] * len(df)
        f = _write(tmp_path / "run.parquet", T=200, mutate=mutate)
        rep = validate_parquet_source(_cfg(f))
        assert rep.ok is False
        assert any("非数值" in i for i in rep.files[0].issues)


class TestNumericHealth:
    def test_nan_is_issue(self, tmp_path):
        def mutate(df):
            df.loc[5:10, "N1"] = np.nan
        f = _write(tmp_path / "run.parquet", T=200, mutate=mutate)
        rep = validate_parquet_source(_cfg(f))
        assert rep.ok is False
        assert any("NaN" in i for i in rep.files[0].issues)

    def test_inf_is_issue(self, tmp_path):
        def mutate(df):
            df.loc[3, "Wf"] = np.inf
        f = _write(tmp_path / "run.parquet", T=200, mutate=mutate)
        rep = validate_parquet_source(_cfg(f))
        assert rep.ok is False
        assert any("Inf" in i for i in rep.files[0].issues)

    def test_zero_variance_is_warning_not_blocking(self, tmp_path):
        def mutate(df):
            df["P3"] = 1.5e6  # 常量列
        f = _write(tmp_path / "run.parquet", T=200, mutate=mutate)
        rep = validate_parquet_source(_cfg(f))
        assert rep.ok is True  # 仅 warning，不阻塞
        assert any("零方差" in w for w in rep.files[0].warnings)


class TestSegmentLength:
    def test_all_segments_too_short_is_issue(self, tmp_path):
        f = _write(tmp_path / "run.parquet", T=30)
        rep = validate_parquet_source(_cfg(f, seq_len=64))
        assert rep.ok is False
        assert any("出不了窗口" in i for i in rep.files[0].issues)

    def test_partial_segment_empty_is_warning(self, tmp_path):
        # T=120: train=84 出窗口；val=18 / test=18 < seq_len=32 → 仅 warning
        f = _write(tmp_path / "run.parquet", T=120)
        rep = validate_parquet_source(_cfg(f, seq_len=32, stride=8))
        assert rep.ok is True
        assert rep.files[0].windows["tr"] > 0
        assert rep.files[0].windows["va"] == 0
        assert any("va 段无窗口" in w for w in rep.files[0].warnings)


class TestSamplingRate:
    def test_uniform_time_passes(self, tmp_path):
        f = _write(tmp_path / "run.parquet", T=200,
                   extra={"t": np.arange(200, dtype="float64") * 1e-3})
        rep = validate_parquet_source(
            _cfg(f), time_column="t", expected_dt=1e-3
        )
        assert rep.ok is True
        assert not rep.files[0].warnings

    def test_non_monotonic_time_is_issue(self, tmp_path):
        t = np.arange(200, dtype="float64")
        t[100] = t[99]  # 重复时刻 → 非严格递增
        f = _write(tmp_path / "run.parquet", T=200, extra={"t": t})
        rep = validate_parquet_source(_cfg(f), time_column="t")
        assert rep.ok is False
        assert any("严格递增" in i for i in rep.files[0].issues)

    def test_jitter_is_warning(self, tmp_path):
        rng = np.random.default_rng(1)
        t = np.cumsum(1e-3 + rng.normal(0, 3e-4, size=200)).astype("float64")
        f = _write(tmp_path / "run.parquet", T=200, extra={"t": t})
        rep = validate_parquet_source(_cfg(f), time_column="t", dt_tol=0.05)
        assert rep.ok is True
        assert any("抖动" in w for w in rep.files[0].warnings)

    def test_expected_dt_mismatch_is_warning(self, tmp_path):
        f = _write(tmp_path / "run.parquet", T=200,
                   extra={"t": np.arange(200, dtype="float64") * 2e-3})
        rep = validate_parquet_source(
            _cfg(f), time_column="t", expected_dt=1e-3
        )
        assert rep.ok is True
        assert any("偏离期望" in w for w in rep.files[0].warnings)

    def test_missing_time_column_is_warning(self, tmp_path):
        f = _write(tmp_path / "run.parquet", T=200)
        rep = validate_parquet_source(_cfg(f), time_column="t")
        assert rep.ok is True
        assert any("不存在" in w for w in rep.files[0].warnings)


class TestBoundaries:
    def test_out_of_range_is_warning(self, tmp_path):
        def mutate(df):
            df["N1"] = 50000.0  # 远超合理转速
        f = _write(tmp_path / "run.parquet", T=200, mutate=mutate)
        rep = validate_parquet_source(
            _cfg(f), boundaries={"N1": (0.0, 15000.0)}
        )
        assert rep.ok is True
        assert any("越界" in w for w in rep.files[0].warnings)

    def test_within_range_no_warning(self, tmp_path):
        f = _write(tmp_path / "run.parquet", T=200)  # 默认 [0,1) 随机
        rep = validate_parquet_source(
            _cfg(f), boundaries={"N1": (-1.0, 2.0)}
        )
        assert rep.ok is True
        assert not any("越界" in w for w in rep.files[0].warnings)


class TestCategoryTags:
    """两层质量分类：data_quality（数据本身）vs training_fit（训练适配）。"""

    def test_tags_parallel_to_messages(self, tmp_path):
        def mutate(df):
            df.loc[5, "N1"] = np.nan       # data_quality issue
        f = _write(tmp_path / "run.parquet", T=30, mutate=mutate)  # 且出不了窗口
        rep = validate_parquet_source(_cfg(f, seq_len=64))
        fr = rep.files[0]
        assert len(fr.issue_tags) == len(fr.issues)
        assert len(fr.warning_tags) == len(fr.warnings)

    def test_nan_is_data_quality(self, tmp_path):
        def mutate(df):
            df.loc[5:10, "N1"] = np.nan
        f = _write(tmp_path / "run.parquet", T=200, mutate=mutate)
        rep = validate_parquet_source(_cfg(f))
        fr = rep.files[0]
        i = next(k for k, m in enumerate(fr.issues) if "NaN" in m)
        assert fr.issue_tags[i] == CATEGORY_DATA_QUALITY

    def test_missing_column_is_training_fit(self, tmp_path):
        f = _write(tmp_path / "run.parquet", T=200, drop=["F"])
        rep = validate_parquet_source(_cfg(f))
        fr = rep.files[0]
        i = next(k for k, m in enumerate(fr.issues) if "缺少列" in m)
        assert fr.issue_tags[i] == CATEGORY_TRAINING_FIT

    def test_window_shortage_is_training_fit(self, tmp_path):
        f = _write(tmp_path / "run.parquet", T=30)
        rep = validate_parquet_source(_cfg(f, seq_len=64))
        fr = rep.files[0]
        i = next(k for k, m in enumerate(fr.issues) if "出不了窗口" in m)
        assert fr.issue_tags[i] == CATEGORY_TRAINING_FIT

    def test_sampling_and_boundary_are_data_quality(self, tmp_path):
        t = np.arange(200, dtype="float64")
        t[100] = t[99]
        def mutate(df):
            df["N1"] = 50000.0
        f = _write(tmp_path / "run.parquet", T=200, extra={"t": t}, mutate=mutate)
        rep = validate_parquet_source(
            _cfg(f), time_column="t", boundaries={"N1": (0.0, 15000.0)}
        )
        fr = rep.files[0]
        i = next(k for k, m in enumerate(fr.issues) if "严格递增" in m)
        assert fr.issue_tags[i] == CATEGORY_DATA_QUALITY
        j = next(k for k, m in enumerate(fr.warnings) if "越界" in m)
        assert fr.warning_tags[j] == CATEGORY_DATA_QUALITY

    def test_summary_counts_by_category(self, tmp_path):
        def mutate(df):
            df.loc[5, "N1"] = np.nan       # data_quality
        f = _write(tmp_path / "run.parquet", T=30, mutate=mutate)   # + training_fit
        rep = validate_parquet_source(_cfg(f, seq_len=64))
        cat = rep.summary["n_by_category"]
        assert cat[CATEGORY_DATA_QUALITY] >= 1
        assert cat[CATEGORY_TRAINING_FIT] >= 1

    def test_format_shows_category(self, tmp_path):
        f = _write(tmp_path / "run.parquet", T=200, drop=["F"])
        rep = validate_parquet_source(_cfg(f))
        assert "training_fit" in rep.format()


class TestSourceErrors:
    def test_missing_source_is_error(self, tmp_path):
        rep = validate_parquet_source(_cfg(tmp_path / "nope.parquet"))
        assert rep.ok is False
        assert rep.errors

    def test_empty_dir_is_error(self, tmp_path):
        rep = validate_parquet_source(_cfg(tmp_path))
        assert rep.ok is False
        assert rep.errors

    def test_max_files_limits_scan(self, tmp_path):
        for i in range(3):
            _write(tmp_path / f"r{i}.parquet", T=200)
        rep = validate_parquet_source(_cfg(tmp_path), max_files=2)
        assert rep.summary["n_files"] == 2
