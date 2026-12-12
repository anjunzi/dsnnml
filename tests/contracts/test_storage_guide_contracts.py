"""Read documentation/AST only; never execute storage or deployment commands."""
import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDES = [
    'S3严格恢复验收', 'S3显式重训验收', 'S3生产输入接入指南', 'S3适配器与算法接入验收',
    'STOR04准备失败恢复合同', '同网格时序S3接入验收-20261126', '对象存储客户端兼容性调研',
    '对象存储接入方案与开发计划', '时序组合对象存储输出审计与计划-20261128',
    '真实S3服务选型与测试配置建议', '真实S3验收准备方案', '真实存储准备失败验收-20261128',
]


def guide(name):
    return (ROOT / 'design' / (name + '.md')).read_text(encoding='utf-8')


@pytest.mark.parametrize('name', GUIDES)
def test_storage_guide_has_current_runtime_and_evidence_boundary(name):
    lead = '\n'.join(guide(name).splitlines()[:9])
    assert '当前推进计划-20261124.md' in lead
    assert 'Python3.8.20' in lead and '3.12仅留存' in lead
    assert '历史' in lead and '不自动' in lead


def test_current_sdk_instruction_uses_current_lock_not_retained_runtime():
    text = guide('S3适配器与算法接入验收').split('## 使用配置与例子', 1)[1]
    lead = text.split('维护者 profile', 1)[0]
    lock = (ROOT / 'deployment/validation/requirements-s3-py38.txt').read_text('utf-8')
    assert 'requirements-s3-py38.txt' in lead
    for pin in ('boto3==1.37.38', 'botocore==1.37.38', 's3transfer==0.11.5', 'urllib3==1.26.20'):
        assert pin in lock and pin in lead
    assert 'Python 3.12 的客户端版本复用已有候选' not in lead


def test_maintainer_input_commands_use_python38_and_real_cli_options():
    section = guide('S3生产输入接入指南').split('### 三个独立命令', 1)[1].split('### Python嵌入方式', 1)[0]
    assert '使用已安装S3可选依赖的Python3.12环境' not in section
    assert 'venv38/bin/python' in section
    assert '--port 8000' in section
    assert 'BASE_URL=http://127.0.0.1:8000' in guide('S3生产输入接入指南')
    for module in ('s3_inputs', 'serve'):
        tree = ast.parse((ROOT / 'scripts' / (module + '.py')).read_text('utf-8'))
        flags = {arg.value for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument'
                 for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)}
        lines = [line for line in section.splitlines() if '-m scripts.' + module in line]
        assert lines
        for line in lines:
            assert set(re.findall(r'--[a-z0-9-]+', line)) <= flags


@pytest.mark.parametrize('variable', ['check', 'preview'])
def test_storage_powershell_examples_require_both_readiness_fields(variable):
    text = guide('S3生产输入接入指南')
    assert 'if (-not $' + variable + '.valid -or -not $' + variable + '.submission_ready)' in text
    assert 'if (-not $' + variable + '.submission_ready)' not in text


def test_temporal_python_example_requires_explicit_retry_choice_and_checks_get():
    text = guide('同网格时序S3接入验收-20261126')
    block = re.search(r'```python\n(.*?)\n```', text, re.S).group(1)
    ast.parse(block)  # Parse only: no requests, data reads, uploads or training.
    assert 'status_response.raise_for_status()' in block
    assert 'retry_requested = False' in block
    assert 'if retry_requested and status["status"] == "failed":' in block


@pytest.mark.parametrize('filename', ['对象存储客户端兼容性调研', '真实S3服务选型与测试配置建议', '真实S3验收准备方案'])
def test_historical_research_does_not_reopen_old_execution_queue(filename):
    text = guide(filename)
    assert '历史方案，不作为当前执行指令' in text
    assert 'S3生产输入接入指南.md' in text
    assert '真实存储准备失败验收-20261128.md' in text


def test_output_examples_require_preflight_and_separate_read_only_input_scope():
    text = guide('对象存储接入方案与开发计划')
    for request in ('cnn-temporal-order.json', 'temporal-order.json'):
        line = "curl -X POST http://127.0.0.1:8000/production-orders -H 'Content-Type: application/json' --data-binary @" + request
        before = text.split(line, 1)[0].splitlines()[-1]
        assert 'valid=true' in before and 'submission_ready=true' in before
    assert 'CNN→LSTM的S3输入仍未开放' in text


def test_current_temporal_acceptance_description_does_not_reject_approved_preparation():
    text = guide('对象存储接入方案与开发计划').split('## 历史入口（2026-11-27', 1)[0]
    assert '后续已限定支持`--preparation-failure`' in text
    assert '它与`--service-exit`互斥' in text
    assert '尚未资格化的`--preparation-failure`' not in text
