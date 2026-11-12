"""Bounded real Linux process/storage failures, only owned synthetic Runs."""
import json
import os
from pathlib import Path
import signal
import sys
from functools import partial

import onnx  # noqa: F401
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import NodeExecutionBackendRegistry, NodeProcessExecutionBackend
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_search_reported_terminal import _body, _bytes, _reported_failure
from tests.service.test_cnn_search_service_exit import _checkpoint_gate
from tests.service.test_pod_service_exit_lifecycle import _await, _observe_node

pytestmark = pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux owned search lifecycle')


def _fault(context, root, window):
    root = Path(root)
    (root / 'entered').touch()
    if window in {'settlement.json', 'supervised-request.json', 'supervised-response.json', 'supervised-exit.json'}:
        original = os.replace
        def replace(source, target, *args, **kwargs):
            result = original(source, target, *args, **kwargs)
            path = Path(target)
            if path.name == 'search-state.json':
                destination = (context.runtime.local_workspace() / 'linux-search-supervision' / window
                               if window == 'settlement.json' else path.parent / window)
                if not destination.exists():
                    destination.write_bytes(b'{incomplete original write')
            return result
        os.replace = replace
        try:
            return _reported_failure(context)
        finally:
            os.replace = original
    return _checkpoint_gate(context, root)


def _registry(component, root, window):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_fault, root=root, window=window)))
    return registry


def _runner(root, window):
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(partial(_registry, root=str(root), window=window)))
    return DefaultJobRunner(execution_backends=backends)


@pytest.mark.parametrize('window', ['request.json', 'launch.json', 'binding.json', 'settlement.json',
    'supervised-request.json', 'supervised-response.json', 'supervised-exit.json'])
def test_incomplete_persistence_never_backfills_or_runs_before_binding(tmp_path_factory, monkeypatch, window):
    from dsnnml.service import linux_search_supervision as supervision
    root = tmp_path_factory.mktemp('lp')
    jobs = root / 'jobs'
    original = Path.open
    if window in {'request.json', 'launch.json'}:
        def fail(path, mode='r', *args, **kwargs):
            if path.parent.name == 'linux-search-supervision' and path.name == window and mode == 'xb':
                with original(path, 'wb') as stream:
                    stream.write(b'{incomplete original write')
                raise OSError('owned launch persistence fault')
            return original(path, mode, *args, **kwargs)
        monkeypatch.setattr(Path, 'open', fail)
    elif window == 'binding.json':
        begin = supervision.begin
        def collision(request):
            directory, launch = begin(request)
            (directory / window).write_bytes(b'{incomplete original write')
            return directory, launch
        monkeypatch.setattr(supervision, 'begin', collision)
    with TestClient(create_app(jobs_dir=jobs, runner=_runner(root, window))) as client:
        response = client.post('/production-orders', json=_body(root / 'data.npz'))
        assert response.status_code == 202, response.text
        source = response.json()['job_id']
        assert _wait(client, source)['status'] == 'failed'
        if window in {'request.json', 'launch.json', 'binding.json'}:
            assert not (root / 'entered').exists(), 'numerical work began without durable identities'
        before = _bytes(jobs / source)
        denied = client.post(f'/jobs/{source}/retry', json={})
        assert denied.status_code == 409, denied.text
        assert _bytes(jobs / source) == before
        assert any(raw == b'{incomplete original write' for raw in before.values())


@pytest.mark.parametrize('action', ['kill_guardian', 'cancel'])
def test_unproven_guardian_loss_or_explicit_cancel_does_not_grant_retry(tmp_path_factory, action):
    root = tmp_path_factory.mktemp('lk')
    jobs = root / 'jobs'
    with TestClient(create_app(jobs_dir=jobs, runner=_runner(root, 'gate'))) as client:
        response = client.post('/production-orders', json=_body(root / 'data.npz'))
        assert response.status_code == 202, response.text
        source = response.json()['job_id']
        assert _await(lambda: (root / 'node.json').exists(), 45)
        directory = jobs / source / 'linux-search-supervision'
        binding = json.loads((directory / 'binding.json').read_bytes())
        alive, close = _observe_node(binding['worker']['identity']['pid'])
        try:
            if action == 'kill_guardian':
                # Fixed identity from our own fixture; no host PID scan.
                from dsnnml.service.pod_process_identity import observe_pod_process
                identity = binding['guardian']
                assert observe_pod_process(identity['identity'], expected_sha256=identity['sha256'])['status'] == 'running'
                os.kill(identity['identity']['pid'], signal.SIGKILL)
            else:
                assert client.post(f'/jobs/{source}/cancel', json={}).status_code == 200
            done = _wait(client, source)
            assert done['status'] == ('failed' if action == 'kill_guardian' else 'canceled'), done
            assert _await(lambda: not alive(), 5)
            if action == 'kill_guardian':
                assert not (directory / 'settlement.json').exists()
            else:
                receipt = json.loads((directory / 'settlement.json').read_bytes())
                assert receipt['reason'] == 'owner_cancel'
                assert receipt['tree_observation']['active_processes'] == 0
            before = _bytes(jobs / source)
            assert client.post(f'/jobs/{source}/retry', json={}).status_code == 409
            assert _bytes(jobs / source) == before
        finally:
            (root / 'release-node').touch()
            assert _await(lambda: not alive(), 30)
            close()
