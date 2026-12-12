"""Stage journal I/O must work when its atomic temporary name exceeds MAX_PATH."""

import pytest

from dsnnml._paths import io_path
from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionResult
from dsnnml.service.stage_manifest import StageManifestStore


def _stage(tmp_path):
    padding = max(1, 235 - len(str(tmp_path / 'stages')) - 1)
    root = tmp_path / ('p' * padding) / 'stages'
    context = NodeExecutionContext('PODIdentification', 'identify', 'identify-stage',
                                   execution_fingerprint='f' * 64, request_id='request-only')
    store = StageManifestStore(root)
    assert len(str(store._path(context))) >= 260
    return root, context, store


def test_started_stage_remains_visible_when_atomic_name_exceeds_legacy_limit(tmp_path):
    root, context, store = _stage(tmp_path)
    store.started(context)
    observed = store.list()
    assert len(observed) == 1
    assert observed[0]['status'] == 'running'
    assert observed[0]['execution_fingerprint'] == 'f' * 64
    assert observed[0]['execution_request_id'] == 'request-only'
    assert observed[0]['cache_reusable'] is False
    assert StageManifestStore(root).list() == observed
    assert store.root == root and store._path(context).parent == root


@pytest.mark.parametrize('terminal', ['succeeded', 'failed'])
def test_terminal_transition_preserves_original_started_record(tmp_path, terminal):
    root, context, store = _stage(tmp_path)
    store.started(context)
    before = store.list()[0]
    if terminal == 'succeeded':
        store.succeeded(context, NodeExecutionResult(metrics={'score': 1.0}))
    else:
        store.failed(context, RuntimeError('synthetic stage failure'))
    after = StageManifestStore(root).list()[0]
    assert after['status'] == terminal
    assert after['started_at'] == before['started_at']
    assert after['execution_fingerprint'] == before['execution_fingerprint']
    assert after['execution_request_id'] == before['execution_request_id']
    assert after['cache_reusable'] is False
    assert not list(io_path(root).glob('*.tmp'))


def test_atomic_replace_failure_keeps_previous_started_manifest(tmp_path, monkeypatch):
    import dsnnml.service.stage_manifest as manifests

    root, context, store = _stage(tmp_path)
    store.started(context)
    before = store.list()
    raw = io_path(store._path(context)).read_bytes()

    def refused(source, target):
        raise OSError('synthetic atomic replace failure')

    monkeypatch.setattr(manifests.os, 'replace', refused)
    with pytest.raises(OSError, match='synthetic atomic replace failure'):
        store.failed(context, RuntimeError('synthetic stage failure'))
    assert io_path(store._path(context)).read_bytes() == raw
    assert StageManifestStore(root).list() == before
    assert len(list(io_path(root).glob('*.tmp'))) == 1
