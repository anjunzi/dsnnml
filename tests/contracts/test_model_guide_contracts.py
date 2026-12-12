"""Model guide commands are descriptions, not permission to run training."""
import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDES = [
    'CNN-LSTM网格时序数据与接入说明', 'CNN候选模型对比评估接入指南', 'CNN多维卷积接入指南',
    'CNN容量验证操作指南', 'CNN自动调参接入指南', 'CNN规则网格回归接入指南',
    'SAC自定义组件接入指南', 'Transformer异常检测接入指南', '同网格时序场候选接入说明',
    '模态截断补偿接入说明',
]


def guide(name):
    return (ROOT / 'design' / (name + '.md')).read_text(encoding='utf-8')


@pytest.mark.parametrize('name', GUIDES)
def test_guide_does_not_run_retained_python312(name):
    text = guide(name)
    assert '.venv312' not in text
    # CLI options are checked from AST only; no script, service or model import.
    for line in text.replace('`\n', ' ').splitlines():
        if '.venv38' not in line or 'python.exe' not in line:
            continue
        match = re.search(r'scripts[/\\]([a-z_]+\.py)', line)
        if match is None:
            continue
        path = ROOT / 'scripts' / match.group(1)
        assert path.is_file()
        tree = ast.parse(path.read_text(encoding='utf-8'))
        options = {arg.value for node in ast.walk(tree) if isinstance(node, ast.Call)
                   and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument'
                   for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)}
        assert set(re.findall(r'--[a-z-]+', line)) <= options, line


@pytest.mark.parametrize('name', ['CNN多维卷积接入指南', 'CNN规则网格回归接入指南'])
def test_cnn_workflow_requires_complete_order_readiness(name):
    text = guide(name)
    section = text.split('## 3. 后端调用顺序', 1)[1].split('## 4.', 1)[0] if name == GUIDES[2] else text.split('## 4. 外部后端的工作', 1)[1].split('## 5.', 1)[0]
    assert '/production-orders/validate' in section
    assert 'submission_ready=true' in section and 'valid=true' in section


def test_cnn_assessment_documents_all_supported_spatial_ranks():
    text = guide('CNN候选模型对比评估接入指南')
    for shape in ('[N,C,L]', '[N,C,H,W]', '[N,C,D,H,W]'):
        assert shape in text
    assert 'component_definition' in text and '不能跨维度' in text


def test_modal_file_reader_scope_is_distinct_from_s3_service_binding():
    section = guide('模态截断补偿接入说明').split('## 数据制品', 1)[1]
    assert '底层数值读取器' in section and 'S3生产入口' in section
    assert '32MiB' in section and '2,000,000' in section


def test_search_and_capacity_examples_do_not_imply_execution_authorization():
    for name in ('CNN容量验证操作指南', 'CNN自动调参接入指南'):
        lead = '\n'.join(guide(name).splitlines()[:12])
        assert '当前推进计划-20261124.md' in lead
        assert '不自动执行' in lead
    assert 'Linux TPE暂停' in '\n'.join(guide('CNN自动调参接入指南').splitlines()[:12])


def test_regression_guide_uses_per_variable_acceptance_not_raw_aggregate_score():
    text = guide('CNN规则网格回归接入指南')
    for token in ('regression-evaluation-v2', 'per_variable', 'raw_aggregate', 'metric_validity'):
        assert token in text
    assert '拒绝恢复并重新训练' not in text
    assert '未命中时展示重新训练' not in text
    assert '未命中则展示重新训练' not in text


def test_sac_candidate_support_and_control_qualification_are_separate():
    text = guide('SAC自定义组件接入指南')
    for token in ('sac-candidates/validate', 'sac-candidates', '预置或自定义', 'submission_status'):
        assert token in text
    assert '前后端只能引用，不能自行声明合格' in text
    assert '不是通用SAC或真实设备安全认证' in text


def test_existing_epoch_recovery_exceptions_are_not_claimed_fixed():
    temporal = guide('同网格时序场候选接入说明')
    assert '来源进度清单缺失时仍可能重执行' in temporal
    assert '尚待行为确认与专项验收' in temporal
    anomaly = guide('Transformer异常检测接入指南')
    assert '只适用于普通本地epoch既有策略' in anomaly
    assert '不以修改文档冒充实现' in anomaly
    assert '不能只用epoch>0' in anomaly


def test_historical_search_branching_does_not_override_linux_unique_successor():
    text = guide('CNN自动调参接入指南')
    assert '不能用本段通用预算说明绕过唯一后继限制' in text
    assert '唯一后继' in text
