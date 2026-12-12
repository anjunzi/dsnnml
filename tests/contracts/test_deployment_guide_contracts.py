"""Deployment documentation checks do not authorize deploying or deleting anything."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDES = [
    'docker/OFFLINE_DELIVERY.md', 'docker/QUICKSTART_OFFLINE.md', 'docker/README.md',
    'docker/交付说明.md', 'docker/清理记录.md', 'minio-test/README.md', 'windows/README.md',
]


def guide(path):
    return (ROOT / 'deployment' / path).read_text('utf-8')


@pytest.mark.parametrize('path', GUIDES)
def test_deployment_guide_has_live_queue_and_nonexecution_boundary(path):
    lead = '\n'.join(guide(path).splitlines()[:9])
    assert '当前推进计划-20261124.md' in lead
    assert 'Python3.8.20' in lead and '3.12仅留存' in lead
    assert '不自动' in lead and '历史' in lead


@pytest.mark.parametrize('path', ['docker/README.md', 'docker/QUICKSTART_OFFLINE.md'])
def test_reuse_instruction_requires_review_not_only_equal_python_version(path):
    text = guide(path)
    assert 'review_required' in text
    assert 'S3' in text and 'SPLIT_DELIVERY.md' in text


def test_windows_stop_is_not_described_as_container_preserving():
    text = guide('windows/README.md')
    assert '`Stop`实际执行`docker compose down`' in text
    assert '移除容器和网络' in text
    assert '保留数据卷不等于保留容器身份或恢复资格' in text


def test_windows_restart_example_does_not_claim_failed_run_resume():
    text = guide('windows/README.md')
    assert '### 6. 重启恢复验证' not in text
    assert '每次生成新幂等键' in text and '不是旧Run续训' in text
    before = text.split('docker restart dsnnml-windows-test-api-1', 1)[0]
    assert '没有排队、运行、取消中或待恢复任务' in before


def test_windows_volume_removal_requires_explicit_disposable_data_review():
    text = guide('windows/README.md')
    before = text.split('.\\Deploy-Windows10.ps1 -Action Stop -RemoveData', 1)[0]
    assert '永久删除任务卷' in before
    assert '仅含可丢弃的合成测试数据' in before
    assert '无恢复/交付引用' in before


def test_minio_bootstrap_does_not_reuse_dated_live_configuration_path():
    text = guide('minio-test/README.md')
    command = next(line for line in text.splitlines() if '-m scripts.prepare_minio_test ' in line)
    assert 'venv38/bin/python' in command
    assert 'minio-test-config-NEW' in command
    assert 'minio-test-config-20261123' not in command
    assert '不能覆盖或重新初始化既有实例' in text


def test_minio_history_does_not_claim_live_health_or_credential_validity():
    text = guide('minio-test/README.md')
    assert '不证明当前容器正在运行' in text
    assert '证书/会话此刻仍有效' in text
    assert '不关闭证书校验' in text


def test_offline_quickstart_requires_both_preflight_fields():
    text = guide('docker/QUICKSTART_OFFLINE.md')
    assert 'valid=true' in text and 'submission_ready=true' in text


def test_handbook_retained_archive_digests_match_registry():
    catalog = json.loads((ROOT / 'deployment/docker/DELIVERY_VERSIONS.json').read_text('utf-8'))
    text = guide('docker/交付说明.md')
    for role in ('environment', 'release'):
        item = catalog[role]
        assert item['delivery_version'] in text
        assert item['sha256'] in text and item['checksum_table_sha256'] in text
        assert re.fullmatch('[0-9a-f]{64}', item['sha256'])
    assert catalog['production_approved'] is False


def test_windows_smoke_targets_distinguish_explicit_graph_from_fixed_surrogate():
    text = guide('windows/README.md')
    assert 'minimal_field_chain' in text and 'minimal_lstm_blackbox' in text
    for component in ('PODReducer', 'GNNTopologyModel', 'PODDecoder'):
        assert component in text
    assert '不是固定`FieldSurrogate`执行器' in text
    assert 'FieldSurrogate 和 LSTMBlackbox 双模型生产单测试' not in text


def test_minio_templates_are_distinct_from_service_and_secret_delivery():
    text = guide('minio-test/README.md')
    assert '公开说明、Dockerfile与Compose模板可能随源码资料收集' in text
    assert '独立MinIO服务/镜像、实例数据和凭据不随算法包交付' in text


def test_operator_messages_match_documented_targets_and_template_scope():
    script = (ROOT / 'deployment/windows/Deploy-Windows10.ps1').read_text('utf-8')
    assert 'Running explicit POD/GNN/PODDecoder field-chain and LSTMBlackbox' in script
    template = (ROOT / 'deployment/minio-test/compose.yaml').read_text('utf-8')
    assert template.startswith('# Public reference template only;')
