# tests/tools/test_config_parser.py
"""ConfigParser 单元测试"""

from pathlib import Path

import pytest
import yaml

from dsnnml.tools.config_parser import ConfigParser

# ─────────────────────────────────────────────────────────────────
# 测试用 YAML fixtures
# ─────────────────────────────────────────────────────────────────

MINIMAL_DEFAULTS = {
    "paths": {
        "physical_boundary_file": "configs/boundaries/aero_engine_v1.yaml",
        "dataset_root": "/data/datasets",
        "checkpoint_root": "/models/checkpoints",
        "onnx_root": "/models/onnx",
        "fmu_root": "/models/fmu",
    },
    "defaults": {
        "reader": {"format": "parquet", "missing_value_strategy": "interpolate"},
        "quality_checker": {
            "tool": "DataQualityChecker",
            "method": "IQR",
            "threshold": 3.0,
        },
        "windower": {"stride": 1},
        "dataset_splitter": {
            "train_ratio": 0.7,
            "val_ratio": 0.15,
            "test_ratio": 0.15,
            "split_strategy": "temporal",
            "dvc_enabled": True,
        },
        "training": {
            "optimizer": "adamw",
        },
        "evaluation": {
            "metrics": ["R2", "RMSE"],
            "onnx_consistency": {"enabled": True, "max_diff_threshold": 1e-5},
        },
        "export": {
            "onnx": {"opset": 18, "optimize": True, "custom_ops": []},
        },
    },
}

VALID_SUBJECT = {
    "subject_id": "SUBJ-TEST-001",
    "subject_name": "测试科目",
    "data_pipeline": {
        "reader": {
            "tool": "MultiSourceReader",
            "source_path": "${paths.dataset_root}/test/raw",
            "channels": 7,
        },
        "quality_checker": {"tool": "DataQualityChecker"},
        "physical_validator": {
            "tool": "PhysicalBoundaryValidator",
            "boundary_file": "${paths.physical_boundary_file}",
        },
        "windower": {"tool": "TimeSeriesWindower", "seq_len": 20, "step_ms": 10},
        "dataset_splitter": {
            "tool": "DatasetSplitter",
            "output_dir": "${paths.dataset_root}/test/splits",
        },
    },
    "model": {
        "primary": {
            "architecture": "LSTMBlackbox",
            "input_spec": {"variables": ["N1", "N2", "Wf"]},
            "output_spec": {"variables": ["F", "SFC"]},
            "config": {"hidden_dims": [32], "seq_len": 20, "dropout": 0.0},
        },
    },
    "training": {
        "executor": "TrainingExecutor",
        "epochs": 10,
        "lr": 1e-3,
        "batch_size": 32,
        "checkpoint_dir": "${paths.checkpoint_root}/test",
    },
    "evaluation": {},
    "export": {
        "onnx": {"output_path": "${paths.onnx_root}/test.onnx"},
    },
}


@pytest.fixture
def tmp_configs(tmp_path: Path):
    """创建临时 shared_defaults 和科目配置文件"""
    defaults_path = tmp_path / "shared_defaults.yaml"
    defaults_path.write_text(yaml.dump(MINIMAL_DEFAULTS), encoding="utf-8")

    subject_path = tmp_path / "test_subject.yaml"
    subject_path.write_text(yaml.dump(VALID_SUBJECT), encoding="utf-8")

    return defaults_path, subject_path, tmp_path


@pytest.fixture
def parser(tmp_configs):
    defaults_path, _, _ = tmp_configs
    return ConfigParser(str(defaults_path))


# ─────────────────────────────────────────────────────────────────
# 正常解析测试
# ─────────────────────────────────────────────────────────────────

class TestValidParse:
    def test_valid_config_parses_successfully(self, parser, tmp_configs):
        _, subject_path, _ = tmp_configs
        result = parser.parse(str(subject_path))
        assert result.is_valid, f"应解析成功，但有错误: {result.errors}"
        assert result.config is not None

    def test_subject_id_preserved(self, parser, tmp_configs):
        _, subject_path, _ = tmp_configs
        result = parser.parse(str(subject_path))
        assert result.config.subject_id == "SUBJ-TEST-001"

    def test_subject_name_preserved(self, parser, tmp_configs):
        _, subject_path, _ = tmp_configs
        result = parser.parse(str(subject_path))
        assert result.config.subject_name == "测试科目"

    def test_training_config_preserved(self, parser, tmp_configs):
        _, subject_path, _ = tmp_configs
        result = parser.parse(str(subject_path))
        assert result.config.training.epochs == 10
        assert result.config.training.lr == pytest.approx(1e-3)


# ─────────────────────────────────────────────────────────────────
# 变量替换测试
# ─────────────────────────────────────────────────────────────────

class TestVariableSubstitution:
    def test_path_variable_substituted(self, parser, tmp_configs):
        _, subject_path, _ = tmp_configs
        result = parser.parse(str(subject_path))
        assert "${paths.dataset_root}" not in result.config.data_pipeline.reader.source_path
        assert "/data/datasets" in result.config.data_pipeline.reader.source_path

    def test_checkpoint_variable_substituted(self, parser, tmp_configs):
        _, subject_path, _ = tmp_configs
        result = parser.parse(str(subject_path))
        assert "/models/checkpoints" in result.config.training.checkpoint_dir


# ─────────────────────────────────────────────────────────────────
# 默认值填充测试
# ─────────────────────────────────────────────────────────────────

class TestDefaultFilling:
    def test_quality_checker_defaults_filled(self, parser, tmp_configs):
        """质量检测器省略了 method 等字段，应从 defaults 填充"""
        _, subject_path, _ = tmp_configs
        result = parser.parse(str(subject_path))
        qc = result.config.data_pipeline.quality_checker
        assert qc.method == "IQR"
        assert qc.threshold == pytest.approx(3.0)

    def test_windower_stride_defaults_filled(self, parser, tmp_configs):
        _, subject_path, _ = tmp_configs
        result = parser.parse(str(subject_path))
        assert result.config.data_pipeline.windower.stride == 1

    def test_split_ratios_defaults_filled(self, parser, tmp_configs):
        _, subject_path, _ = tmp_configs
        result = parser.parse(str(subject_path))
        sp = result.config.data_pipeline.dataset_splitter
        assert sp.train_ratio == pytest.approx(0.7)
        assert sp.val_ratio == pytest.approx(0.15)
        assert sp.test_ratio == pytest.approx(0.15)


# ─────────────────────────────────────────────────────────────────
# 校验规则测试
# ─────────────────────────────────────────────────────────────────

class TestValidation:
    def _make_config(self, tmp_path, overrides: dict) -> tuple:
        """构建临时配置文件，overrides 会深度更新 VALID_SUBJECT"""
        import copy
        subject = copy.deepcopy(VALID_SUBJECT)
        self._deep_update(subject, overrides)

        defaults_path = tmp_path / "defaults.yaml"
        defaults_path.write_text(yaml.dump(MINIMAL_DEFAULTS), encoding="utf-8")
        subject_path = tmp_path / "subject.yaml"
        subject_path.write_text(yaml.dump(subject), encoding="utf-8")
        return str(defaults_path), str(subject_path)

    def _deep_update(self, base: dict, updates: dict) -> None:
        for k, v in updates.items():
            if isinstance(v, dict) and k in base and isinstance(base[k], dict):
                self._deep_update(base[k], v)
            else:
                base[k] = v

    def test_missing_subject_id_is_error(self, tmp_path):
        defaults_path, subject_path = self._make_config(tmp_path, {})
        # 删除 subject_id
        data = yaml.safe_load(Path(subject_path).read_text())
        del data["subject_id"]
        Path(subject_path).write_text(yaml.dump(data))

        parser = ConfigParser(defaults_path)
        result = parser.parse(subject_path)
        assert not result.is_valid
        assert any(e.field == "subject_id" for e in result.errors)

    def test_seq_len_mismatch_is_error(self, tmp_path):
        """windower.seq_len=20 但 model.seq_len=50 → error"""
        defaults_path, subject_path = self._make_config(
            tmp_path,
            {"model": {"primary": {"config": {"seq_len": 50, "hidden_dims": [32], "dropout": 0.0}}}},
        )
        parser = ConfigParser(defaults_path)
        result = parser.parse(subject_path)
        assert not result.is_valid
        assert any(e.field == "seq_len" for e in result.errors)

    def test_split_ratio_sum_error(self, tmp_path):
        """train+val+test > 1.0 → error"""
        defaults_path, subject_path = self._make_config(
            tmp_path,
            {"data_pipeline": {"dataset_splitter": {
                "tool": "DatasetSplitter",
                "output_dir": "/tmp",
                "train_ratio": 0.7,
                "val_ratio": 0.2,
                "test_ratio": 0.2,
            }}},
        )
        parser = ConfigParser(defaults_path)
        result = parser.parse(subject_path)
        assert not result.is_valid
        assert any(e.field == "dataset_splitter" for e in result.errors)

    def test_pinn_empty_equations_is_error(self, tmp_path):
        """pinn.enabled=true 但 equations 为空 → error"""
        defaults_path, subject_path = self._make_config(
            tmp_path,
            {"model": {"pinn": {"enabled": True, "equations": []}}},
        )
        parser = ConfigParser(defaults_path)
        result = parser.parse(subject_path)
        assert not result.is_valid
        assert any("pinn.equations" in e.field for e in result.errors)

    def test_auxiliary_without_custom_ops_is_valid(self, tmp_path):
        """matmul 化 GNNTopologyModel 无需自定义算子：有 auxiliary 且 custom_ops 为空也合法。"""
        defaults_path, subject_path = self._make_config(
            tmp_path,
            {
                "model": {
                    "auxiliary": {
                        "architecture": "GNNTopologyModel",
                        "input_spec": {"variables": ["x"]},
                        "output_spec": {"variables": ["y"]},
                        "config": {},
                    }
                },
                "export": {"onnx": {
                    "output_path": "/tmp/test.onnx",
                    "custom_ops": [],   # matmul GNN 无需任何自定义算子
                }},
            },
        )
        parser = ConfigParser(defaults_path)
        result = parser.parse(subject_path)
        assert result.is_valid, [str(e) for e in result.errors]

    def test_auxiliary_with_legacy_gnn_op_warns(self, tmp_path):
        """仍声明 GNNMessagePassingOp 不再报错，但提示其多余（告警）。"""
        defaults_path, subject_path = self._make_config(
            tmp_path,
            {
                "model": {
                    "auxiliary": {
                        "architecture": "GNNTopologyModel",
                        "input_spec": {"variables": ["x"]},
                        "output_spec": {"variables": ["y"]},
                        "config": {},
                    }
                },
                "export": {"onnx": {
                    "output_path": "/tmp/test.onnx",
                    "custom_ops": ["GNNMessagePassingOp"],
                }},
            },
        )
        parser = ConfigParser(defaults_path)
        result = parser.parse(subject_path)
        assert result.is_valid, [str(e) for e in result.errors]
        assert any("GNNMessagePassingOp" in w for w in result.warnings)

    def test_random_split_warning(self, tmp_path):
        """random 切分策略应产生 warning，但不是 error"""
        defaults_path, subject_path = self._make_config(
            tmp_path,
            {"data_pipeline": {"dataset_splitter": {
                "tool": "DatasetSplitter",
                "output_dir": "/tmp",
                "split_strategy": "random",
            }}},
        )
        parser = ConfigParser(defaults_path)
        result = parser.parse(subject_path)
        assert result.is_valid, f"random 切分不应是 error: {result.errors}"
        assert any("random" in w for w in result.warnings)


# ─────────────────────────────────────────────────────────────────
# 独立训练模板（科目解耦：能力层单独训练，configs/templates/）
# ─────────────────────────────────────────────────────────────────

_REPO_ROOT = Path(__file__).parents[2]


class TestStandaloneTemplates:
    """configs/templates/ 独立训练模板契约：schema 与科目配置同构、解析必须通过。"""

    @pytest.fixture
    def repo_parser(self):
        return ConfigParser(str(_REPO_ROOT / "configs" / "shared_defaults.yaml"))

    def test_standalone_lstm_parses_valid(self, repo_parser):
        result = repo_parser.parse(
            str(_REPO_ROOT / "configs" / "templates" / "standalone_lstm.yaml"))
        assert result.is_valid, [str(e) for e in result.errors]
        assert result.config.subject_id.startswith("STANDALONE-")
        assert result.config.model.primary is not None
        assert result.config.model.auxiliary is None

    def test_standalone_gnn_parses_valid_without_primary(self, repo_parser):
        """仅 auxiliary 的配置必须能解析（runner 的辅助代理轨入口）。"""
        result = repo_parser.parse(
            str(_REPO_ROOT / "configs" / "templates" / "standalone_gnn.yaml"))
        assert result.is_valid, [str(e) for e in result.errors]
        assert result.config.model.primary is None
        assert result.config.model.auxiliary is not None
        assert result.config.model.auxiliary.architecture == "GNNTopologyModel"

    def test_physical_validator_optional(self, repo_parser):
        """独立训练数据未必有物理边界文件 → physical_validator 可省略。"""
        result = repo_parser.parse(
            str(_REPO_ROOT / "configs" / "templates" / "standalone_lstm.yaml"))
        assert result.is_valid
        assert result.config.data_pipeline.physical_validator is None

    def test_model_without_primary_and_auxiliary_is_error(self, tmp_path):
        defaults_path = tmp_path / "defaults.yaml"
        defaults_path.write_text(yaml.dump(MINIMAL_DEFAULTS), encoding="utf-8")
        bad = {**VALID_SUBJECT, "model": {"pinn": {"enabled": False, "equations": []}}}
        subject_path = tmp_path / "bad.yaml"
        subject_path.write_text(yaml.dump(bad), encoding="utf-8")
        result = ConfigParser(str(defaults_path)).parse(str(subject_path))
        assert not result.is_valid
        assert any("至少其一" in e.message for e in result.errors)
