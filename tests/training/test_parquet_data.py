# tests/training/test_parquet_data.py
"""ParquetLoader 真实数据加载器单元测试（用合成 parquet 验证契约 + 防泄露）"""

import numpy as np
import pytest

from dsnnml.training.data import INPUT_VARIABLES, OUTPUT_VARIABLES
from dsnnml.training.parquet_data import (
    ParquetDataConfig,
    make_parquet_dataset,
    make_parquet_loaders,
)

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")


def _write_parquet(path, T, *, n1_as_time=False, rename=None, drop=None):
    """造一个 T 行的合成 parquet，列为规范变量名。

    n1_as_time=True 时把 N1 列设为行号，用作时间标记以验证切分不泄露。
    """
    cols = {}
    rng = np.random.default_rng(0)
    for v in INPUT_VARIABLES:
        cols[v] = rng.random(T).astype("float32")
    for v in OUTPUT_VARIABLES:
        cols[v] = rng.random(T).astype("float32")
    if n1_as_time:
        cols["N1"] = np.arange(T, dtype="float32")
    df = pd.DataFrame(cols)
    if rename:
        df = df.rename(columns=rename)
    if drop:
        df = df.drop(columns=drop)
    df.to_parquet(path)
    return path


class TestShapesAndContract:
    def test_window_shapes(self, tmp_path):
        f = _write_parquet(tmp_path / "run.parquet", T=300)
        cfg = ParquetDataConfig(source_path=str(f), seq_len=10, stride=5)
        (xtr, ytr), (xva, yva), (xte, yte) = make_parquet_dataset(cfg)
        assert xtr.shape[1:] == (10, 7)
        assert ytr.shape[1:] == (10, 3)
        # train 段 210 行 → (210-10)//5 + 1 = 41 窗口
        assert xtr.shape[0] == 41
        assert xtr.shape[0] == ytr.shape[0]

    def test_loaders_iterate(self, tmp_path):
        f = _write_parquet(tmp_path / "run.parquet", T=300)
        cfg = ParquetDataConfig(source_path=str(f), seq_len=16, stride=4, batch_size=8)
        train, val, test = make_parquet_loaders(cfg)
        x, y = next(iter(train))
        assert x.shape[1:] == (16, 7)
        assert y.shape[1:] == (16, 3)
        assert x.shape[0] == y.shape[0]


class TestNoLeakage:
    def test_temporal_split_disjoint(self, tmp_path):
        # N1 设为行号；train 窗口里的最大 N1 必须 < val 窗口里的最小 N1，
        # 否则说明窗口跨越了切分边界（泄露）。
        f = _write_parquet(tmp_path / "run.parquet", T=300, n1_as_time=True)
        cfg = ParquetDataConfig(source_path=str(f), seq_len=10, stride=5)
        (xtr, _), (xva, _), (xte, _) = make_parquet_dataset(cfg)
        n1 = INPUT_VARIABLES.index("N1")
        tr_max = xtr[..., n1].max().item()
        va_min, va_max = xva[..., n1].min().item(), xva[..., n1].max().item()
        te_min = xte[..., n1].min().item()
        assert tr_max < va_min, "train 与 val 时间区间重叠 → 泄露"
        assert va_max < te_min, "val 与 test 时间区间重叠 → 泄露"

    def test_window_does_not_cross_boundary(self, tmp_path):
        # train 段恰好 210 行（行 0..209），其窗口内 N1 不应出现 >=210 的值
        f = _write_parquet(tmp_path / "run.parquet", T=300, n1_as_time=True)
        cfg = ParquetDataConfig(source_path=str(f), seq_len=10, stride=5)
        (xtr, _), _, _ = make_parquet_dataset(cfg)
        n1 = INPUT_VARIABLES.index("N1")
        assert xtr[..., n1].max().item() <= 209


class TestVariableMapping:
    def test_raw_columns_renamed(self, tmp_path):
        f = _write_parquet(
            tmp_path / "run.parquet", T=120,
            rename={"N1": "n1_rpm", "F": "Fn"},
        )
        cfg = ParquetDataConfig(
            source_path=str(f), seq_len=8, stride=4,
            variable_mapping={"n1_rpm": "N1", "Fn": "F"},
        )
        (xtr, ytr), _, _ = make_parquet_dataset(cfg)
        assert xtr.shape[1:] == (8, 7)
        assert ytr.shape[1:] == (8, 3)

    def test_missing_column_raises(self, tmp_path):
        f = _write_parquet(tmp_path / "run.parquet", T=120, drop=["F"])
        cfg = ParquetDataConfig(source_path=str(f), seq_len=8)
        with pytest.raises(KeyError, match="缺少列"):
            make_parquet_dataset(cfg)


class TestMultiFileAndEdgeCases:
    @pytest.mark.parametrize("row", [17, 26])
    @pytest.mark.parametrize("column", ["N1", "F"])
    @pytest.mark.parametrize("value", [float("nan"), float("inf"), 1e100])
    def test_rejects_nonfinite_selected_values_even_outside_windows(self, tmp_path, row, column, value):
        f = _write_parquet(tmp_path / "invalid.parquet", T=27)
        frame = pd.read_parquet(f)
        frame[column] = frame[column].astype("float64")
        frame.loc[row, column] = value
        frame.to_parquet(f)
        with pytest.raises(ValueError, match="finite float32"):
            make_parquet_dataset(ParquetDataConfig(source_path=str(f), seq_len=4, stride=4))

    def test_multiple_files_pooled(self, tmp_path):
        _write_parquet(tmp_path / "a.parquet", T=300)
        _write_parquet(tmp_path / "b.parquet", T=300)
        cfg = ParquetDataConfig(source_path=str(tmp_path), seq_len=10, stride=5)
        (xtr, _), _, _ = make_parquet_dataset(cfg)
        # 两个文件各 41 个 train 窗口 → 汇总 82
        assert xtr.shape[0] == 82

    def test_segment_shorter_than_seqlen_skipped(self, tmp_path):
        # T=30，各段都 < seq_len=64 → 无窗口，返回空但形状合法
        f = _write_parquet(tmp_path / "run.parquet", T=30)
        cfg = ParquetDataConfig(source_path=str(f), seq_len=64)
        (xtr, ytr), _, _ = make_parquet_dataset(cfg)
        assert xtr.shape == (0, 64, 7)
        assert ytr.shape == (0, 64, 3)

    def test_missing_source_raises(self, tmp_path):
        cfg = ParquetDataConfig(source_path=str(tmp_path / "nope.parquet"), seq_len=8)
        with pytest.raises(FileNotFoundError):
            make_parquet_dataset(cfg)

    def test_empty_dir_raises(self, tmp_path):
        cfg = ParquetDataConfig(source_path=str(tmp_path), seq_len=8)
        with pytest.raises(FileNotFoundError):
            make_parquet_dataset(cfg)
