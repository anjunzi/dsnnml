"""HTTP recovery with real owned workers and storage/queue failure boundaries."""

import json
from concurrent.futures import Future
from copy import deepcopy
from functools import partial

import torch
from fastapi.testclient import TestClient

from dsnnml.service import cnn_temporal_execution
from dsnnml.service import ordinary_process_authority as ordinary
from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    InlineNodeExecutionBackend,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_api import request_body as request_body
from tests.service.test_cnn_temporal_component_recovery import (
    _fail_at_progress,
    _failure_backend,
    saved_parameters,
)
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_restart_stop_fence_api import _storage_fault


def _no_updates(context):
    original = torch.optim.Adam.step
    def forbidden(*args, **kwargs):
        raise AssertionError("completed CNN temporal recovery repeated optimizer update")
    torch.optim.Adam.step = forbidden
    try:
        return cnn_temporal_execution.execute_cnn_temporal_node(context)
    finally:
        torch.optim.Adam.step = original


def _no_update_registry(component):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, _no_updates))
    return registry


def _no_update_backend(unused_factory):
    return NodeProcessExecutionBackend(_no_update_registry)


def _failed_source(client, body, monkeypatch, progress=(1, 0)):
    with monkeypatch.context() as boundary:
        boundary.setattr(cnn_temporal_execution, "NodeProcessExecutionBackend",
                         partial(_failure_backend, expected_progress=progress))
        response = client.post('/production-orders', json=body)
        assert response.status_code == 202, response.text
        source = response.json()['job_id']
        result = _wait(client, source)
    assert result['status'] == 'failed', result
    assert 'test storage returned failure after durable progress manifest' in result['error']
    assert client.post(f'/jobs/{source}/retry/validate', json={}).json()['eligible']
    return source


def _reject_without_mutation(client, jobs, source):
    before = files(jobs / source)
    runs = client.get('/jobs').json()
    preview = client.post(f'/jobs/{source}/retry/validate', json={})
    assert preview.status_code == 200 and not preview.json()['eligible'], preview.text
    assert preview.json()['issues'][0]['code'] == 'RECOVERY_STOP_UNVERIFIED'
    rejected = client.post(f'/jobs/{source}/retry', json={})
    assert rejected.status_code == 409 and rejected.json()['error']['code'] == 'RECOVERY_STOP_UNVERIFIED', rejected.text
    assert client.get('/jobs').json() == runs
    assert files(jobs / source) == before


def test_recorded_source_faults_and_multigeneration_completed_delivery(trained_source, request_body, monkeypatch):
    saved_parameters(request_body)
    jobs = trained_source.parent
    repository = ProductionOrderRepository(jobs)
    encoder_before = files(trained_source)
    with TestClient(create_app(jobs_dir=jobs)) as client:
        source = _failed_source(client, request_body, monkeypatch)
        saved = repository.get_run(source)
        source_before = files(jobs / source)
        processes = saved[ordinary.FIELD]['processes']
        assert {entry['node_id'] for entry in processes.values()} == {'cnn', 'lstm'}
        assert all(entry['state'] == 'stopped' for entry in processes.values())
        node = next(iter(processes))
        faults = []
        for key in (ordinary.FIELD, ordinary.REQUIRED):
            value = deepcopy(saved)
            value.pop(key)
            faults.append(value)
        for key, replacement in [('binding', '0' * 64), ('processes', {}), ('returned', False)]:
            value = deepcopy(saved)
            value[ordinary.FIELD][key] = replacement
            faults.append(value)
        for key, replacement in [('request_sha256', 'invalid'), ('state', 'intent'), ('node_id', 'foreign')]:
            value = deepcopy(saved)
            value[ordinary.FIELD]['processes'][node][key] = replacement
            faults.append(value)
        for value in faults:
            # Deliberate corruption of this test's fresh SQLite record only.
            _storage_fault(jobs, source, lambda run: (run.clear(), run.update(value)))
            _reject_without_mutation(client, jobs, source)
            assert repository.get_run(source) == value
        _storage_fault(jobs, source, lambda run: (run.clear(), run.update(saved)))
        with monkeypatch.context() as boundary:
            boundary.setattr(cnn_temporal_execution, 'NodeProcessExecutionBackend',
                             partial(_failure_backend, expected_progress=(2, 0)))
            response = client.post(f'/jobs/{source}/retry', json={})
            assert response.status_code == 202, response.text
            child = response.json()['job_id']
            result = _wait(client, child)
        assert result['status'] == 'failed', result
        assert 'test storage returned failure after durable progress manifest' in result['error']
        # The injected I/O failure happens after the durable checkpoint but
        # before its progress event, so the checkpoint is the progress evidence.
        checkpoints = list((jobs / child / 'cnn_temporal_training').glob('*-resume.json'))
        assert len(checkpoints) == 1
        assert json.loads(checkpoints[0].read_text(encoding='utf-8'))['completed_epoch'] == 2
        child_before = files(jobs / child)
        child_saved = repository.get_run(child)
        assert client.post(f'/jobs/{child}/retry/validate', json={}).json()['eligible']
        for target, mutation in [(source, lambda r: r[ordinary.FIELD].update(processes={})),
                                 (child, lambda r: r.pop(ordinary.CLAIM))]:
            _storage_fault(jobs, target, mutation)
            _reject_without_mutation(client, jobs, child)
            original = saved if target == source else child_saved
            _storage_fault(jobs, target, lambda run: (run.clear(), run.update(original)))
    # Reopen, recover into a third Run, and guard updates inside real workers.
    with TestClient(create_app(jobs_dir=jobs)) as client, monkeypatch.context() as boundary:
        boundary.setattr(cnn_temporal_execution, 'NodeProcessExecutionBackend', _no_update_backend)
        response = client.post(f'/jobs/{child}/retry', json={'idempotency_key': 'generation-three'})
        assert response.status_code == 202, response.text
        target = response.json()['job_id']
        result = _wait(client, target)
        assert result['status'] == 'succeeded' and result['attempt'] == 3, result
        card = client.get(f'/jobs/{target}/card').json()
        assert card['training']['resumed_from_epoch'] == 2
        assert card['training']['resume_source_job_id'] == child
        assert not [e for e in client.get(f'/jobs/{target}/events').json() if e['event'] == 'epoch']
        assert client.get(f'/jobs/{target}/model').status_code == 200
        replay = client.post(f'/jobs/{child}/retry', json={'idempotency_key': 'generation-three'})
        assert replay.status_code == 202 and replay.json()['job_id'] == target
    assert files(jobs / source) == source_before
    assert files(jobs / child) == child_before
    assert files(trained_source) == encoder_before


def test_queued_source_authority_change_refuses_before_execution(trained_source, request_body, monkeypatch):
    saved_parameters(request_body, interval=1)
    jobs = trained_source.parent
    with TestClient(create_app(jobs_dir=jobs)) as client:
        source = _failed_source(client, request_body, monkeypatch, (0, 1))
        source_before = files(jobs / source)
        queue = []
        def hold(function, *args):
            queue.append((function, args))
            return Future()
        with monkeypatch.context() as boundary:
            boundary.setattr(client.app.state.manager._pool, 'submit', hold)
            response = client.post(f'/jobs/{source}/retry', json={'idempotency_key': 'queued-change'})
        assert response.status_code == 202, response.text
        target = response.json()['job_id']
        _storage_fault(jobs, source, lambda run: run.pop(ordinary.REQUIRED))
        function, args = queue.pop()
        function(*args)
        result = _wait(client, target)
        assert result['status'] == 'failed' and '凭据' in result['error'], result
        assert not (jobs / target / 'cnn_temporal_training').exists()
        assert not [e for e in client.get(f'/jobs/{target}/events').json() if e['event'] == 'epoch']
        assert ordinary.FIELD not in ProductionOrderRepository(jobs).get_run(target)
        assert files(jobs / source) == source_before


def test_old_inline_source_cannot_gain_launch_authority(trained_source, request_body):
    saved_parameters(request_body)
    jobs = trained_source.parent
    registry = NodeRunnerRegistry()
    for component in ('CNNFieldEncoder', 'LSTMBlackbox'):
        registry.register(FunctionNodeRunner(component, partial(_fail_at_progress, expected_progress=(1, 0))))
    with TestClient(create_app(jobs_dir=jobs, runner=DefaultJobRunner(node_runners=registry))) as client:
        response = client.post('/production-orders', json=request_body)
        assert response.status_code == 202, response.text
        source = response.json()['job_id']
        result = _wait(client, source)
        assert result['status'] == 'failed', result
        assert 'test storage returned failure after durable progress manifest' in result['error']
    repository = ProductionOrderRepository(jobs)
    saved = repository.get_run(source)
    assert ordinary.FIELD not in saved
    with TestClient(create_app(jobs_dir=jobs)) as client:
        _reject_without_mutation(client, jobs, source)
    assert repository.get_run(source) == saved


def test_enrolled_inline_dispatch_is_untracked_not_stop_proof(trained_source, request_body, monkeypatch):
    saved_parameters(request_body)
    jobs = trained_source.parent
    registry = NodeRunnerRegistry()
    for component in ('CNNFieldEncoder', 'LSTMBlackbox'):
        registry.register(FunctionNodeRunner(component, partial(_fail_at_progress, expected_progress=(1, 0))))
    with TestClient(create_app(jobs_dir=jobs)) as client:
        with monkeypatch.context() as boundary:
            boundary.setattr(cnn_temporal_execution, 'NodeProcessExecutionBackend',
                             lambda unused_factory: InlineNodeExecutionBackend(registry))
            response = client.post('/production-orders', json=request_body)
            assert response.status_code == 202, response.text
            source = response.json()['job_id']
            result = _wait(client, source)
        assert result['status'] == 'failed', result
        assert 'test storage returned failure after durable progress manifest' in result['error']
        authority = ProductionOrderRepository(jobs).get_run(source)[ordinary.FIELD]
        assert authority['returned'] is True
        assert authority['processes'] == {'untracked': {'state': 'unknown', 'role': 'node'}}
        _reject_without_mutation(client, jobs, source)
