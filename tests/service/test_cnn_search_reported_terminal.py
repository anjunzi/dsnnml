"""New owned terminal responses require durable supervision before retry."""
import json
import os
from concurrent.futures import Future
from functools import partial
from pathlib import Path

import onnx  # noqa: F401 -- native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.cancellation import CancellationToken
from dsnnml._paths import plain_path
from dsnnml.service.app import create_app
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.node_execution_backend import NodeExecutionBackendRegistry, NodeProcessExecutionBackend
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_cnn_api import _dataset, _request, _wait


def _reported_failure(context, window='batch'):
    class FailAfterBatch(CancellationToken):
        def raise_if_requested(self, safe_point=''):
            if window == 'batch' and safe_point == 'cnn_batch_checkpoint_complete':
                raise RuntimeError('owned reported terminal failure')
            super().raise_if_requested(safe_point)
    context.cancellation_token = FailAfterBatch()
    import builtins
    original_open, original_replace = builtins.open, os.replace
    def fail_export(path, mode='r', *args, **kwargs):
        if window == 'export' and isinstance(path, (str, bytes, os.PathLike)) and str(path).endswith('.onnx') and 'w' in mode:
            raise OSError('owned export file failure')
        return original_open(path, mode, *args, **kwargs)
    def fail_publish(source, target, *args, **kwargs):
        destination = plain_path(target)
        if window == 'publish' and destination == plain_path(context.runtime.local_workspace() / 'cnn/cnn_field.pt'):
            raise OSError('owned publish file failure')
        return original_replace(source, target, *args, **kwargs)
    builtins.open, os.replace = fail_export, fail_publish
    try:
        return execute_cnn_field(context)
    finally:
        builtins.open, os.replace = original_open, original_replace


def _registry(component, window='batch'):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_reported_failure, window=window)))
    return registry


def _body(path):
    _dataset(path)
    body = _request(path)
    body['delivery_options'] = {'onnx_simplify': False, 'fmu_readiness_check': False}
    body['recipe_snapshot']['nodes'][0]['parameters'].update(epochs=1, batch_size=10,
        checkpoint_interval_batches=1,
        hpo={'search_space': {'lr': [.001]}, 'max_trials': 1, 'timeout_seconds': 120, 'seed': 9})
    return body


def _bytes(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}


@pytest.mark.skipif(os.name != 'nt', reason='Owned Windows Job terminal contract')
def test_reported_failure_restores_committed_batch_with_supervisor_budget(tmp_path_factory):
    root = tmp_path_factory.mktemp('rt')
    body = _body(root / 'data.npz')
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(_registry))
    jobs = root / 'jobs'
    with TestClient(create_app(jobs_dir=jobs, runner=DefaultJobRunner(execution_backends=backends))) as client:
        created = client.post('/production-orders', json=body)
        assert created.status_code == 202, created.text
        source = created.json()['job_id']
        done = _wait(client, source)
        assert done['status'] == 'failed' and 'owned reported terminal failure' in done['error'], done
    source_root = jobs / source
    saved = _bytes(source_root)
    with TestClient(create_app(jobs_dir=jobs)) as client:
        preview = client.post(f'/jobs/{source}/retry/validate', json={})
        assert preview.status_code == 200 and preview.json()['eligible'], preview.text
        response = client.post(f'/jobs/{source}/retry', json={'idempotency_key': 'reported-terminal'})
        assert response.status_code == 202, response.text
        done = _wait(client, response.json()['job_id'])
        assert done['status'] == 'succeeded', done
        summary = done['summary']
        assert summary['resumed_candidate']['resumed_from_batch'] == 1
        assert summary['search_budget']['reserved_epochs'] == 2
        receipt = json.loads(next((source_root / 'hpo').glob('*/supervised-exit.json')).read_bytes())
        assert receipt['schema_version'] == '1.2' and receipt['exitcode'] == 0
        assert summary['search_budget']['prior_elapsed_seconds'] >= receipt['elapsed_seconds_upper_bound']
        assert client.get(f"/jobs/{done['job_id']}/model").status_code == 200
    assert _bytes(source_root) == saved


@pytest.mark.skipif(os.name != 'nt', reason='Owned Windows Job terminal contract')
@pytest.mark.parametrize('window', ['export', 'publish'])
def test_reported_delivery_failure_reuses_completed_candidate(tmp_path_factory, window):
    root = tmp_path_factory.mktemp('rd')
    jobs = root / 'jobs'
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(partial(_registry, window=window)))
    with TestClient(create_app(jobs_dir=jobs, runner=DefaultJobRunner(execution_backends=backends))) as client:
        response = client.post('/production-orders', json=_body(root / 'data.npz'))
        assert response.status_code == 202, response.text
        source = response.json()['job_id']
        done = _wait(client, source)
        assert done['status'] == 'failed' and f'owned {window} file failure' in done['error'], done
    source_root = jobs / source
    state = json.loads(next((source_root / 'hpo').glob('*/search-state.json')).read_bytes())
    assert len(state['trials']) == 1 and state['phase'] == 'failed'
    saved = _bytes(source_root)
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post(f'/jobs/{source}/retry', json={'idempotency_key': window})
        assert response.status_code == 202, response.text
        child = response.json()['job_id']
        done = _wait(client, child)
        assert done['status'] == 'succeeded', done
        assert done['summary']['resumed_trials'] == 1
        assert done['summary']['search_budget']['reserved_epochs'] == 1
        events = [json.loads(line) for path in (jobs / child).rglob('events.jsonl')
                  for line in path.read_text('utf-8').splitlines() if line.strip()]
        assert events and not any(event.get('event') == 'epoch' for event in events)
        assert _bytes(source_root) == saved


@pytest.mark.skipif(os.name != 'nt', reason='Owned Windows Job terminal contract')
@pytest.mark.parametrize('name,partial_write', [('supervised-request.json', False),
    ('supervised-response.json', False), ('supervised-exit.json', False), ('supervised-exit.json', True)])
def test_failed_receipt_persistence_never_grants_retry(tmp_path_factory, monkeypatch, name, partial_write):
    root = tmp_path_factory.mktemp('rp')
    jobs = root / 'jobs'
    original_open = Path.open
    def fail_receipt(path, mode='r', *args, **kwargs):
        if path.name == name and mode in {'x', 'xb'}:
            if partial_write:
                with original_open(path, 'wb') as stream:
                    stream.write(b'{"schema_version":')
            raise OSError('owned receipt persistence failure')
        return original_open(path, mode, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', fail_receipt)
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(_registry))
    with TestClient(create_app(jobs_dir=jobs, runner=DefaultJobRunner(execution_backends=backends))) as client:
        response = client.post('/production-orders', json=_body(root / 'data.npz'))
        assert response.status_code == 202, response.text
        source = response.json()['job_id']
        assert _wait(client, source)['status'] == 'failed'
    monkeypatch.setattr(Path, 'open', original_open)
    saved = _bytes(jobs / source)
    with TestClient(create_app(jobs_dir=jobs)) as client:
        before = client.get('/jobs').json()
        preview = client.post(f'/jobs/{source}/retry/validate', json={})
        assert preview.status_code == 200 and not preview.json()['eligible'], preview.text
        response = client.post(f'/jobs/{source}/retry', json={})
        assert response.status_code == 409 and response.json()['error']['code'] == 'HPO_RECOVERY_NOT_READY'
        assert client.get('/jobs').json() == before
    assert _bytes(jobs / source) == saved


@pytest.mark.skipif(os.name == 'nt', reason='Linux requires its own intact persistent receipt')
def test_linux_reported_failure_without_receipt_never_infers_qualification(tmp_path_factory):
    root = tmp_path_factory.mktemp('rl')
    jobs = root / 'jobs'
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(_registry))
    with TestClient(create_app(jobs_dir=jobs, runner=DefaultJobRunner(execution_backends=backends))) as client:
        response = client.post('/production-orders', json=_body(root / 'data.npz'))
        assert response.status_code == 202, response.text
        source = response.json()['job_id']
        assert _wait(client, source)['status'] == 'failed'
        # Actual storage loss in this owned fixture; do not reconstruct a proof
        # from settlement, response, or the terminal journal on next access.
        next((jobs / source).glob('hpo/*/supervised-exit.json')).unlink()
        assert not list((jobs / source).glob('hpo/*/supervised-exit.json'))
        preview = client.post(f'/jobs/{source}/retry/validate', json={})
        assert preview.status_code == 200 and not preview.json()['eligible'], preview.text
        response = client.post(f'/jobs/{source}/retry', json={})
        assert response.status_code == 409 and response.json()['error']['code'] == 'HPO_RECOVERY_NOT_READY'


def test_completed_search_final_commit_failure_reuses_candidates_without_training(tmp_path_factory, monkeypatch):
    from dsnnml.service.order_repository import ProductionOrderRepository

    root = tmp_path_factory.mktemp('rc')
    jobs = root / 'jobs'
    original = ProductionOrderRepository.upsert_run
    failures = []
    def fail_commit(repository, info):
        if info['status'] == 'succeeded' and not failures:
            failures.append(info['job_id'])
            raise OSError('owned final Run commit failure')
        return original(repository, info)
    monkeypatch.setattr(ProductionOrderRepository, 'upsert_run', fail_commit)
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post('/production-orders', json=_body(root / 'data.npz'))
        assert response.status_code == 202, response.text
        source = response.json()['job_id']
        done = _wait(client, source)
        assert done['status'] == 'failed' and failures == [source], done
        saved = _bytes(jobs / source)
        preview = client.post(f'/jobs/{source}/retry/validate', json={})
        assert preview.status_code == 200 and preview.json()['eligible'], preview.text
        response = client.post(f'/jobs/{source}/retry', json={'idempotency_key': 'completed-terminal'})
        assert response.status_code == 202, response.text
        child = response.json()['job_id']
        done = _wait(client, child)
        assert done['status'] == 'succeeded', done
        summary = done['summary']
        assert summary['resumed_trials'] == 1 and summary['resumed_candidate'] is None
        assert summary['search_budget']['reserved_epochs'] == 1
        receipt = json.loads(next((jobs / source / 'hpo').glob('*/supervised-exit.json')).read_bytes())
        assert receipt['reported_outcome'] == 'succeeded'
        assert summary['search_budget']['prior_elapsed_seconds'] >= receipt['elapsed_seconds_upper_bound']
        events = [json.loads(line) for path in (jobs / child).rglob('events.jsonl')
                  for line in path.read_text('utf-8').splitlines() if line.strip()]
        assert events and not any(event.get('event') == 'epoch' for event in events)
        assert client.get(f'/jobs/{child}/model').status_code == 200
        assert _bytes(jobs / source) == saved


@pytest.fixture(scope='module')
def reported_source(tmp_path_factory):
    root = tmp_path_factory.mktemp('rf')
    jobs = root / 'jobs'
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(_registry))
    with TestClient(create_app(jobs_dir=jobs, runner=DefaultJobRunner(execution_backends=backends))) as client:
        response = client.post('/production-orders', json=_body(root / 'data.npz'))
        assert response.status_code == 202, response.text
        source = response.json()['job_id']
        assert _wait(client, source)['status'] == 'failed'
    return jobs, source


@pytest.mark.skipif(os.name != 'nt', reason='Owned Windows Job terminal contract')
@pytest.mark.parametrize('fault', ['response_bytes', 'response_missing', 'response_identity_rehashed',
    'phase_rehashed', 'tree_not_empty', 'budget_exhausted', 'time_undercharge', 'v1_downgrade'])
def test_terminal_evidence_fault_refuses_before_new_run(reported_source, fault):
    import hashlib

    jobs, source = reported_source
    root = jobs / source
    attempt, = (root / 'hpo').iterdir()
    receipt_path = attempt / 'supervised-exit.json'
    response_path = attempt / 'supervised-response.json'
    journal_path = attempt / 'search-state.json'
    originals = {p: p.read_bytes() for p in (receipt_path, response_path, journal_path)}
    receipt = json.loads(originals[receipt_path])
    try:
        if fault == 'response_bytes':
            response_path.write_bytes(b'corrupt response')
        elif fault == 'response_missing':
            response_path.rename(attempt / 'held-response.json')
        elif fault == 'response_identity_rehashed':
            response = json.loads(originals[response_path])
            response['request_id'] = 'different-owned-execution'
            raw = json.dumps(response).encode()
            response_path.write_bytes(raw)
            receipt.update(response_sha256=hashlib.sha256(raw).hexdigest(), response_size_bytes=len(raw))
        elif fault == 'phase_rehashed':
            state = json.loads(originals[journal_path])
            state['phase'] = 'completed'
            raw = json.dumps(state).encode()
            journal_path.write_bytes(raw)
            receipt.update(journal_phase='completed', journal_sha256=hashlib.sha256(raw).hexdigest(), journal_size_bytes=len(raw))
        elif fault == 'tree_not_empty':
            receipt['tree_observation']['active_processes'] = 1
        elif fault == 'budget_exhausted':
            receipt['elapsed_seconds_upper_bound'] = 120
        elif fault == 'time_undercharge':
            receipt['elapsed_seconds_upper_bound'] = 0
        elif fault == 'v1_downgrade':
            for key in ('reported_outcome', 'response_sha256', 'response_size_bytes'):
                receipt.pop(key)
            receipt.update(schema_version='1.1', scope='owned_node_process_exit_without_response', exitcode=23)
            receipt['tree_observation']['exitcode'] = 23
        receipt_path.write_text(json.dumps(receipt), encoding='utf-8')
        before = _bytes(root)
        with TestClient(create_app(jobs_dir=jobs)) as client:
            previous = client.get('/jobs').json()
            preview = client.post(f'/jobs/{source}/retry/validate', json={})
            assert preview.status_code == 200 and not preview.json()['eligible'], preview.text
            response = client.post(f'/jobs/{source}/retry', json={'idempotency_key': fault})
            assert response.status_code == 409 and response.json()['error']['code'] == 'HPO_RECOVERY_NOT_READY'
            assert client.get('/jobs').json() == previous
        assert _bytes(root) == before
    finally:
        if (attempt / 'held-response.json').exists():
            (attempt / 'held-response.json').rename(response_path)
        for path, raw in originals.items():
            path.write_bytes(raw)


@pytest.mark.skipif(os.name != 'nt', reason='Owned Windows Job terminal contract')
def test_queued_terminal_response_change_refuses_before_candidate_import(reported_source, monkeypatch):
    jobs, source = reported_source
    root = jobs / source
    response_path = next((root / 'hpo').glob('*/supervised-response.json'))
    original = response_path.read_bytes()
    with TestClient(create_app(jobs_dir=jobs)) as client:
        queue = []
        def hold(function, *args):
            queue.append((function, args))
            return Future()
        with monkeypatch.context() as boundary:
            boundary.setattr(client.app.state.manager._pool, 'submit', hold)
            response = client.post(f'/jobs/{source}/retry', json={'idempotency_key': 'queued-terminal-response'})
        assert response.status_code == 202, response.text
        target = response.json()['job_id']
        try:
            response_path.write_bytes(b'changed after admission')
            before = _bytes(root)
            function, args = queue.pop()
            function(*args)
            done = _wait(client, target)
            assert done['status'] == 'failed' and 'verified supervision' in done['error'], done
            assert not list((jobs / target).glob('hpo/*/trial-*'))
            assert _bytes(root) == before
            assert client.get(f'/jobs/{target}/model').status_code == 409
        finally:
            response_path.write_bytes(original)
