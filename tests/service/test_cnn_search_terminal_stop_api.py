"""A child-written search terminal state is not a supervisor stop receipt."""
import json
import os
from functools import partial

import onnx  # noqa: F401 -- native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml._paths import plain_path
from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.app import create_app
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.node_execution_backend import NodeExecutionBackendRegistry, NodeProcessExecutionBackend
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_cnn_api import _dataset, _request, _wait


def _terminal_exit(context, phase):
    class FailAfterBatch(CancellationToken):
        def raise_if_requested(self, safe_point=''):
            if safe_point == 'cnn_batch_checkpoint_complete':
                if phase == 'canceled':
                    raise CancellationRequested('owned terminal window', safe_point)
                raise RuntimeError('owned terminal window')
            super().raise_if_requested(safe_point)
    original = os.replace
    def replace(source, destination, *args, **kwargs):
        result = original(source, destination, *args, **kwargs)
        path = plain_path(destination)
        if path.name == 'search-state.json' and json.loads(path.read_text('utf-8'))['phase'] == phase:
            os._exit(23)
        return result
    os.replace = replace
    if phase != 'completed':
        context.cancellation_token = FailAfterBatch()
    try:
        return execute_cnn_field(context)
    finally:
        os.replace = original


def _registry(component, phase):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_terminal_exit, phase=phase)))
    return registry


@pytest.mark.parametrize('phase', ['failed', 'canceled', 'completed'])
@pytest.mark.parametrize('retain_receipt', [True, False])
def test_terminal_hard_exit_requires_original_owned_stop_proof(tmp_path_factory, phase, retain_receipt):
    tmp_path = tmp_path_factory.mktemp('th')
    _dataset(tmp_path / 'data.npz')
    body = _request(tmp_path / 'data.npz')
    body['delivery_options'] = {'onnx_simplify': False, 'fmu_readiness_check': False}
    body['recipe_snapshot']['nodes'][0]['parameters'].update(epochs=1, batch_size=10,
        checkpoint_interval_batches=1,
        hpo={'search_space': {'lr': [.001]}, 'max_trials': 1, 'timeout_seconds': 120, 'seed': 9})
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(partial(_registry, phase=phase)))
    jobs = tmp_path / 'jobs'
    with TestClient(create_app(jobs_dir=jobs, runner=DefaultJobRunner(execution_backends=backends))) as client:
        response = client.post('/production-orders', json=body)
        assert response.status_code == 202, response.text
        source = response.json()['job_id']
        done = _wait(client, source)
        assert done['status'] == 'failed' and 'exitcode=23' in done['error'], done
    root = jobs / source
    attempt, = (root / 'hpo').iterdir()
    state = json.loads((attempt / 'search-state.json').read_text('utf-8'))
    assert state['phase'] == phase and state['recovery_ready'] is True
    receipt = attempt / 'supervised-exit.json'
    assert receipt.is_file(), 'new owned empty tree must durably settle terminal hard exit'
    if not retain_receipt:
        receipt.unlink()  # Storage-loss fixture; never fabricate a replacement.
    preserved = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}
    with TestClient(create_app(jobs_dir=jobs)) as client:
        before = client.get('/jobs').json()
        preview = client.post(f'/jobs/{source}/retry/validate', json={})
        if retain_receipt:
            assert preview.status_code == 200 and preview.json()['eligible'], preview.text
            response = client.post(f'/jobs/{source}/retry', json={'idempotency_key': 'terminal'})
            assert response.status_code == 202, response.text
            done = _wait(client, response.json()['job_id'])
            assert done['status'] == 'succeeded', done
            if phase == 'completed':
                assert done['summary']['resumed_trials'] == 1
                assert done['summary']['search_budget']['reserved_epochs'] == 1
                assert not [e for e in client.get(f"/jobs/{done['job_id']}/events").json() if e['event'] == 'epoch']
            else:
                assert done['summary']['resumed_candidate']['resumed_from_batch'] == 1
                assert done['summary']['search_budget']['reserved_epochs'] == 2
            assert preserved == {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            return
        assert preview.status_code == 200 and not preview.json()['eligible'], preview.text
        assert preview.json()['issues'][0]['code'] == 'HPO_RECOVERY_NOT_READY'
        response = client.post(f'/jobs/{source}/retry', json={'idempotency_key': 'terminal'})
        assert response.status_code == 409 and response.json()['error']['code'] == 'HPO_RECOVERY_NOT_READY'
        assert client.get('/jobs').json() == before
    assert preserved == {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}
