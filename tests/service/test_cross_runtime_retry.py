"""Opt-in same-host, real stopped-process recovery across owned Python runtimes.

Reuses the existing filesystem interruption fixture. All acceptance assertions
use production HTTP; no database rows, source receipts or identities are edited.
"""
import json
import os
import subprocess
from pathlib import Path

import onnx  # noqa: F401 -- native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_lstm_snapshot_api import _request
from tests.service.test_pod_service_exit_lifecycle import _await, _observe_node
from tests.training.runtime_resume_worker import hashes


@pytest.mark.skipif(not os.environ.get('DSNNML_MIGRATION_SOURCE_PYTHON'), reason='explicit source runtime required')
def test_retry_keeps_stop_authority_and_refuses_incompatible_runtime(tmp_path):
    # Preserve the venv entry path rather than dereferencing to system Python.
    source_python = Path(os.environ['DSNNML_MIGRATION_SOURCE_PYTHON']).absolute()
    assert source_python.is_file()
    expectation = os.environ.get('DSNNML_MIGRATION_EXPECT', 'restored')
    assert expectation in {'restored', 'reject-optimizer-schema'}
    request = _request(tmp_path, seed=19)
    request.update(device='cpu', initialization_policy='fresh')
    (tmp_path / 'order.json').write_text(json.dumps(request), encoding='utf-8')
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               CUDA_VISIBLE_DEVICES='', GRPC_ENABLE_FORK_SUPPORT='0', PYTHONDONTWRITEBYTECODE='1')
    alive, close = lambda: False, lambda: None
    with (tmp_path / 'host.log').open('wb') as log:
        host = subprocess.Popen([str(source_python), '-B', '-m', 'tests.service.test_ordinary_service_exit_api',
                                 str(tmp_path), 'thread', 'epoch'], stdout=log, stderr=log, env=env,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        try:
            assert _await(lambda: (tmp_path / 'node.json').exists() or host.poll() is not None, 45)
            assert host.poll() is None, (tmp_path / 'host.log').read_text(errors='replace')
            assert _await(lambda: (tmp_path / 'accepted.json').exists(), 5)
            source = json.loads((tmp_path / 'accepted.json').read_text())['job_id']
            node = json.loads((tmp_path / 'node.json').read_text())
            alive, close = _observe_node(node['pid'])
            (tmp_path / 'exit').touch()
            assert host.wait(timeout=5) == 74
            assert _await(lambda: not alive(), 5), 'source worker survived owner exit'
        finally:
            (tmp_path / 'release-node').touch()
            (tmp_path / 'exit').touch()
            if host.poll() is None:
                host.kill()
                host.wait(timeout=5)
            try:
                assert _await(lambda: not alive(), 30)
            finally:
                close()
    source_root = tmp_path / 'jobs' / source
    before = hashes(source_root / 'checkpoints')
    assert before
    with TestClient(create_app(jobs_dir=source_root.parent, execution_mode='thread')) as client:
        preview = client.post(f'/jobs/{source}/retry/validate', json={})
        assert preview.status_code == 200 and preview.json()['eligible'], preview.text
        assert 'ordinary_recorded_processes_stopped' in preview.json()['checked']
        assert 'runtime_compatibility' in preview.json()['pending_checks']
        body = {'idempotency_key': 'owned-cross-runtime-retry'}
        response = client.post(f'/jobs/{source}/retry', json=body)
        assert response.status_code == 202, response.text
        target = response.json()['job_id']
        result = _wait(client, target)
        events = client.get(f'/jobs/{target}/events').json()
        epochs = [event['epoch'] for event in events if event['event'] == 'epoch']
        if expectation == 'restored':
            assert result['status'] == 'succeeded', result
            assert result['summary']['resumed_from_epoch'] == 1
            assert result['summary']['resume_source_job_id'] == source
            assert epochs == [2]
            assert client.get(f'/jobs/{target}/model').status_code == 200
        else:
            assert result['status'] == 'failed', result
            assert 'required resume rejected: checkpoint_state_invalid' in result['error']
            assert not epochs
            assert client.get(f'/jobs/{target}/model').status_code == 409
            assert not list((source_root.parent / target / 'checkpoints').rglob('*.pt'))
        repeated = client.post(f'/jobs/{source}/retry', json=body)
        assert repeated.status_code == 202 and repeated.json()['job_id'] == target
        assert hashes(source_root / 'checkpoints') == before
        (tmp_path / 'outcome.json').write_text(json.dumps({
            'source_runtime': str(source_python), 'source_job_id': source, 'target_job_id': target,
            'admission': preview.json(), 'result': result, 'epoch_events': epochs,
            'source_checkpoints_unchanged': True, 'idempotency_preserved': True,
        }, indent=2), encoding='utf-8')
