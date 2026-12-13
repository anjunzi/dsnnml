"""Keep copyable sample commands bounded; these tests do not execute commands."""
import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GENERATORS = [
    ('minimal_lstm_blackbox', 'generate_minimal_lstm_dataset'),
    ('minimal_field_chain', 'generate_minimal_field_dataset'),
    ('minimal_field_surrogate', 'generate_minimal_field_surrogate_dataset'),
    ('minimal_rbf_reconstruction', 'generate_minimal_rbf_dataset'),
    ('minimal_reduction_rom', 'generate_minimal_reduction_rom_datasets'),
    ('minimal_transformer_anomaly', 'generate_minimal_anomaly_dataset'),
]


def read(name):
    return (ROOT / name).read_text(encoding='utf-8')


@pytest.mark.parametrize('group,script', GENERATORS)
def test_generation_examples_choose_new_non_source_output(group, script):
    text = read('sample_data/' + group + '/README.md')
    lines = [line for line in text.splitlines() if line.startswith('& ') and script + '.py' in line]
    assert lines
    # Join PowerShell continuation lines before inspecting the copied command.
    commands = text.replace('`\n', ' ').splitlines()
    for line in commands:
        if not line.startswith('& ') or script + '.py' not in line:
            continue
        match = re.search(r'--output-dir\s+(\S+)', line)
        assert match, 'generator defaults can overwrite shipped samples: ' + line
        assert match.group(1).startswith('.artifact-work\\'), line
        assert 'sample_data\\' not in match.group(1), line


@pytest.mark.parametrize('group,script', GENERATORS)
def test_documented_generator_options_exist_without_importing_or_executing(group, script):
    tree = ast.parse(read('scripts/' + script + '.py'))
    options = {arg.value for node in ast.walk(tree) if isinstance(node, ast.Call)
               and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument'
               for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)}
    commands = read('sample_data/' + group + '/README.md').replace('`\n', ' ').splitlines()
    for line in commands:
        if line.startswith('& ') and script + '.py' in line:
            assert set(re.findall(r'--[a-z-]+', line)) <= options


def test_sync_snapshot_is_not_current_admission_or_an_automatic_uri_conversion():
    text = read('sample_data/MINIO_SYNC.md')
    assert '同网格时序S3仍关闭' not in text
    assert '2026-11-26历史快照' in text
    assert 'submission_ready' in text and '不会自动变为可提交的S3订单' in text
    assert '同网格时序S3接入验收-20261126.md' in text


def test_sac_current_example_does_not_enable_deferred_fmu_or_overwrite_samples():
    text = read('sample_data/minimal_sac_simulation/README.md')
    assert '--fmu' not in text
    assert 'FMU暂缓' in text and '.venv38' in text
    assert '--output-dir sample_data/' not in text
    assert '不读取上一步生成目录' in text  # The verifier generates its own fixture.


def test_pod_example_names_the_controlled_interpreter():
    text = read('examples/pod_identification_preflight/README.md')
    assert '\npython -m ' not in text
    assert '& .\\.venv38\\Scripts\\python.exe -B -m examples.pod_identification_preflight.prepare_request' in text


@pytest.mark.parametrize('group', ['minimal_lstm_blackbox', 'minimal_field_chain'])
def test_submission_example_uses_prepared_request_and_explicit_readiness(group):
    text = read('sample_data/' + group + '/README.md').split('## 对接已有服务' if group == 'minimal_lstm_blackbox'
                                                          else '## 提交普通 PINN 示例到已有服务', 1)[1]
    assert 'Get-Content sample_data\\' not in text
    assert '.artifact-work\\sample-current-01\\' + group in text
    assert '/production-orders/validate' in text and '$preview.valid' in text and '$preview.submission_ready' in text


def test_sample_count_uses_static_and_generated_requests_separately():
    from dsnnml.domain.component_registry import component_catalog

    paths = list((ROOT / 'sample_data').glob('minimal_*/production_order*.json'))
    assert len(paths) == 17 and len({p.parent for p in paths}) == 14
    text = read('sample_data/README.md')
    assert '19 份生产请求和 5 份仅数据预检请求' in text
    assert f"全部 {len(component_catalog(status='production'))} 个生产组件" in text
    assert '17 张生产模板' in text and '另生成 PODProjection、PODIdentification 两份请求' in text


def test_same_grid_verifier_documents_its_own_two_runs_and_preserved_output():
    text = read('sample_data/minimal_same_grid_temporal/README.md')
    assert '--output-dir .artifact-work\\same-grid-verification-01' in text
    assert '两个独立' in text and '不读取上一步生成目录' in text
