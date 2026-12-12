"""Actual tiny CNN failures; storage/queue boundary faults, no simulated fit."""

from concurrent.futures import Future
from copy import deepcopy
from functools import partial

import onnx  # noqa: F401
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service import ordinary_process_authority as ordinary
from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_cnn_api import _dataset, _request, _wait
from tests.service.test_onnx_import_hard_exit import _preserved_files
from tests.service.test_onnx_service_exit import _registry
from tests.service.test_restart_stop_fence_api import _storage_fault


def _failure(tmp_path, device="cpu"):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA hardware")
    _dataset(tmp_path / 'data.npz')
    order = _request(tmp_path / 'data.npz')
    order['device'] = device
    order['delivery_options'] = {'onnx_simplify': False, 'fmu_readiness_check': False}
    (tmp_path / 'release-node').touch()
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(partial(_registry, root=str(tmp_path))))
    return order, DefaultJobRunner(execution_backends=backends)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_durable_authority_faults_and_multigeneration_http(tmp_path, device):
    order, runner = _failure(tmp_path, device)
    jobs = tmp_path / 'jobs'
    repository = ProductionOrderRepository(jobs)
    with TestClient(create_app(jobs_dir=jobs, runner=runner)) as client:
        source = client.post('/production-orders', json=order).json()['job_id']
        assert _wait(client, source)['status'] == 'failed'
        saved = repository.get_run(source)
        assert saved[ordinary.FIELD]['contract'] == (
            'ordinary-local-cpu-launch-v1' if device == 'cpu' else 'ordinary-local-cuda-launch-v1')
        assert saved['device'] == device
        assert saved[ordinary.FIELD]['returned'] is True
        assert all(p['state'] == 'stopped' for p in saved[ordinary.FIELD]['processes'].values())
        assert client.post(f'/jobs/{source}/retry/validate', json={}).json()['eligible']
        # Stale status writers cannot introduce, replace or erase internal proof.
        stale = deepcopy(saved)
        for key in (ordinary.FIELD, ordinary.REQUIRED):
            stale.pop(key)
        stale[ordinary.CLAIM] = {'forged': True}
        repository.upsert_run(stale)
        assert repository.get_run(source) == saved
        preserved = _preserved_files(jobs / source)
        node_key = next(iter(saved[ordinary.FIELD]['processes']))
        faults = []
        for field in (ordinary.FIELD, ordinary.REQUIRED):
            value = deepcopy(saved)
            value.pop(field)
            faults.append(value)
        for field, replacement in [('binding', '0'*64), ('scope', 'owned_tree_exit'),
                                   ('contract', 'ordinary-local-cuda-launch-v1' if device == 'cpu'
                                    else 'ordinary-local-cpu-launch-v1'),
                                   ('returned', False), ('processes', {})]:
            value = deepcopy(saved)
            value[ordinary.FIELD][field] = replacement
            faults.append(value)
        for field, replacement in [('state', 'intent'), ('process', saved[ordinary.FIELD]['owner']),
                                   ('request_sha256', 'invalid'), ('node_id', 'unregistered')]:
            value = deepcopy(saved)
            value[ordinary.FIELD]['processes'][node_key][field] = replacement
            faults.append(value)
        value = deepcopy(saved)
        value[ordinary.FIELD]['processes'][node_key]['process']['sha256'] = '0'*64
        faults.append(value)
        value = deepcopy(saved)
        value['device'] = 'cuda:1' if device.startswith('cuda') else 'cuda:0'
        faults.append(value)
        for value in faults:
            _storage_fault(jobs, source, lambda run: (run.clear(), run.update(value)))
            before = client.get('/jobs').json()
            preview = client.post(f'/jobs/{source}/retry/validate', json={})
            assert preview.status_code == 200 and not preview.json()['eligible'], preview.text
            assert preview.json()['issues'][0]['code'] == 'RECOVERY_STOP_UNVERIFIED'
            rejected = client.post(f'/jobs/{source}/retry', json={})
            assert rejected.status_code == 409 and rejected.json()['error']['code'] == 'RECOVERY_STOP_UNVERIFIED'
            assert client.get('/jobs').json() == before
            assert repository.get_run(source) == value
            assert _preserved_files(jobs / source) == preserved
        _storage_fault(jobs, source, lambda run: (run.clear(), run.update(saved)))
        child = client.post(f'/jobs/{source}/retry', json={}).json()['job_id']
        assert _wait(client, child)['status'] == 'failed'
        assert not [e for e in client.get(f'/jobs/{child}/events').json() if e['event'] == 'epoch']
        assert client.post(f'/jobs/{child}/retry/validate', json={}).json()['eligible']
        child_saved = repository.get_run(child)
        for target, mutation in [(source, lambda r: r[ordinary.FIELD].update(processes={})),
                                 (child, lambda r: r.pop(ordinary.CLAIM))]:
            _storage_fault(jobs, target, mutation)
            response = client.post(f'/jobs/{child}/retry', json={})
            assert response.status_code == 409 and response.json()['error']['code'] == 'RECOVERY_STOP_UNVERIFIED'
            original = saved if target == source else child_saved
            _storage_fault(jobs, target, lambda run: (run.clear(), run.update(original)))
    with TestClient(create_app(jobs_dir=jobs)) as client:
        accepted = client.post(f'/jobs/{child}/retry', json={'idempotency_key': 'generation-three'})
        assert accepted.status_code == 202, accepted.text
        target = accepted.json()['job_id']
        result = _wait(client, target)
        assert result['status'] == 'succeeded', result
        assert result['device'] == device
        assert result['attempt'] == 3 and result['summary']['resumed_from_epoch'] == 2
        assert not [e for e in client.get(f'/jobs/{target}/events').json() if e['event'] == 'epoch']
        assert client.get(f'/jobs/{target}/model').status_code == 200
    assert _preserved_files(jobs / source) == preserved


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_queued_authority_change_refuses_before_node_execution(tmp_path, monkeypatch, device):
    order, runner = _failure(tmp_path, device)
    jobs = tmp_path / 'jobs'
    with TestClient(create_app(jobs_dir=jobs, runner=runner)) as client:
        source = client.post('/production-orders', json=order).json()['job_id']
        assert _wait(client, source)['status'] == 'failed'
        queue = []
        def hold(function, *args):
            queue.append((function, args))
            return Future()
        with monkeypatch.context() as boundary:
            boundary.setattr(client.app.state.manager._pool, 'submit', hold)
            response = client.post(f'/jobs/{source}/retry', json={'idempotency_key': 'queue'})
        assert response.status_code == 202, response.text
        target = response.json()['job_id']
        _storage_fault(jobs, source, lambda run: run[ordinary.FIELD].update(processes={}))
        function, args = queue.pop()
        function(*args)
        result = _wait(client, target)
        assert result['status'] == 'failed' and '凭据' in result['error']
        assert not (jobs / target / 'cnn').exists()
        assert not [e for e in client.get(f'/jobs/{target}/events').json() if e['event'] == 'epoch']
        assert ordinary.FIELD not in ProductionOrderRepository(jobs).get_run(target)


@pytest.mark.parametrize('mode', ['thread', 'process'])
@pytest.mark.parametrize('after_start', [False, True], ids=['before-start', 'before-bind'])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_unresolved_launch_intent_never_qualifies_recovery(tmp_path, monkeypatch, mode, after_start, device):
    from multiprocessing.process import BaseProcess
    order, _ = _failure(tmp_path, device)
    jobs = tmp_path / 'jobs'
    original = BaseProcess.start
    owned = []
    def interrupted(process):
        if process.name.startswith('dsnnml-'):
            if after_start:
                original(process)
                owned.append(process)
            raise OSError('owned OS launch boundary interruption')
        return original(process)
    with TestClient(create_app(jobs_dir=jobs, execution_mode=mode)) as client:
        with monkeypatch.context() as boundary:
            boundary.setattr(BaseProcess, 'start', interrupted)
            response = client.post('/production-orders', json=order)
            assert response.status_code == 202, response.text
            source = response.json()['job_id']
            result = _wait(client, source)
        assert result['status'] == 'failed', result
        assert all(not process.is_alive() for process in owned)
        saved = ProductionOrderRepository(jobs).get_run(source)
        assert any(p['state'] == 'intent' for p in saved[ordinary.FIELD]['processes'].values())
        preview = client.post(f'/jobs/{source}/retry/validate', json={}).json()
        assert not preview['eligible'] and preview['issues'][0]['code'] == 'RECOVERY_STOP_UNVERIFIED'
        rejected = client.post(f'/jobs/{source}/retry', json={})
        assert rejected.status_code == 409 and rejected.json()['error']['code'] == 'RECOVERY_STOP_UNVERIFIED'
        assert not [e for e in client.get(f'/jobs/{source}/events').json() if e['event'] == 'epoch']


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_old_unenrolled_failure_cannot_acquire_default_service_authority(tmp_path, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA hardware")
    from tests.service.test_service import _production_request
    def fail(context):
        raise RuntimeError('unenrolled runner failure')
    jobs = tmp_path / 'jobs'
    request = _production_request()
    request["device"] = device
    with TestClient(create_app(jobs_dir=jobs, runner=fail)) as client:
        source = client.post('/production-orders', json=request).json()['job_id']
        assert _wait(client, source)['status'] == 'failed'
    repository = ProductionOrderRepository(jobs)
    saved = repository.get_run(source)
    assert ordinary.FIELD not in saved
    with TestClient(create_app(jobs_dir=jobs)) as client:
        preview = client.post(f'/jobs/{source}/retry/validate', json={}).json()
        assert not preview['eligible'] and preview['issues'][0]['code'] == 'RECOVERY_STOP_UNVERIFIED'
        assert client.post(f'/jobs/{source}/retry', json={}).status_code == 409
    assert repository.get_run(source) == saved
