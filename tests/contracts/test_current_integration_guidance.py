"""Current operator instructions must not regress to retired scope statements."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_coupling_commands_use_the_current_controlled_python():
    content = (ROOT / "design/耦合运算API对接指南.md").read_text("utf-8")
    commands = [line for block in re.findall(r"```powershell\s*(.*?)```", content, re.S)
                for line in block.splitlines() if "verify_coupling_api.py" in line]
    assert len(commands) == 2
    assert all(".venv38" in line and " -B " in line for line in commands)
    assert all(".venv312" not in line for line in commands)


@pytest.mark.parametrize("name", ["API接入总规范", "外部团队任务与验收清单"])
def test_current_publication_guidance_distinguishes_v3_v4_and_production(name):
    content = (ROOT / "design" / (name + ".md")).read_text("utf-8")
    lead = content.split("## 当前同网格时序 S3 接入", 1)[0] if name.startswith("API") else content.split("P1操作交付", 1)[0]
    for text in ("v3", "v4", "CPU/fresh/ONNX", "默认", "真实存储准备失败验收-20261128.md", "生产资格"):
        assert text in lead
    assert "当前只验证预置独立LSTM" not in lead
    assert "其它组合仍未开放输出" not in lead


def test_data_guide_keeps_business_state_outside_algorithm_recovery():
    lead = (ROOT / "design/数据集与数据库对接规范.md").read_text("utf-8").splitlines()[2]
    for term in ("限定S3输入", "物化校验", "Run/订单数据库", "输入权限不等于模型输出权限", "S3生产输入接入指南.md"):
        assert term in lead
    assert "当前仍按现有本地数据接入" not in lead
