"""Owned CPU search service loss: stop direct processes, never infer recovery."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from functools import partial

import onnx  # noqa: F401 -- native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml._paths import plain_path
from dsnnml.service.app import create_app
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.node_execution_backend import NodeExecutionBackendRegistry, NodeProcessExecutionBackend
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_cnn_search_reported_terminal import _body, _bytes
from tests.service.test_pod_service_exit_lifecycle import _await, _observe_node


def _checkpoint_gate(context, root):
    root = Path(root)
    original = os.replace
    def replace(source, destination, *args, **kwargs):
        result = original(source, destination, *args, **kwargs)
        path = plain_path(destination)
        if path.name == 'search-state.json':
            state = json.loads(path.read_text('utf-8'))
            if state.get('active_checkpoint') is not None and not (root / 'node.json').exists():
                if (root / 'deep-descendants').exists():
                    subprocess.Popen([sys.executable, '-B', str(Path(__file__).with_name('search_descendant_helper.py')), str(root)])
                    assert _await(lambda: all((root / ('descendant-%d.pid' % depth)).exists() for depth in range(3)), 5)
                with (root / 'node.pending').open('x', encoding='utf-8') as stream:
                    json.dump(dict(pid=os.getpid(), parent=os.getppid(), run_id=context.runtime.run_id), stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                original(root / 'node.pending', root / 'node.json')
                deadline = time.monotonic() + 25
                while not (root / 'release-node').exists() and time.monotonic() < deadline:
                    time.sleep(.05)
                raise RuntimeError('owned search gate released; never continue training after owner loss')
        return result
    os.replace = replace
    try:
        return execute_cnn_field(context)
    finally:
        os.replace = original


def _registry(component, root):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_checkpoint_gate, root=root)))
    return registry


def _host(root, mode):
    root = Path(root)
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(partial(_registry, root=str(root))))
    with TestClient(create_app(jobs_dir=root / 'jobs', execution_mode=mode,
                              runner=DefaultJobRunner(execution_backends=backends))) as client:
        response = client.post('/production-orders', json=json.loads((root / 'order.json').read_text()))
        assert response.status_code == 202, response.text
        (root / 'accepted.pending').write_text(json.dumps({**response.json(), 'service_pid': os.getpid()}))
        os.replace(root / 'accepted.pending', root / 'accepted.json')
        assert _await(lambda: (root / 'exit-service').exists(), 60)
        os._exit(74)


@pytest.mark.parametrize('mode', ['thread', 'process'])
@pytest.mark.skipif(os.name != 'nt', reason='Windows owner death lacks a surviving durable search guardian')
def test_service_exit_stops_serial_search_but_does_not_grant_retry(tmp_path_factory, mode):
    root = tmp_path_factory.mktemp('cs')
    (root / 'order.json').write_text(json.dumps(_body(root / 'data.npz')), encoding='utf-8')
    alive, close = lambda: False, lambda: None
    owner_alive, owner_close = lambda: False, lambda: None
    with (root / 'host.log').open('wb') as log:
        host = subprocess.Popen([sys.executable, '-B', '-m', 'tests.service.test_cnn_search_service_exit', str(root), mode],
            stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        try:
            assert _await(lambda: (root / 'node.json').exists() or host.poll() is not None, 45)
            assert host.poll() is None, (root / 'host.log').read_text(errors='replace')
            assert _await(lambda: (root / 'accepted.json').exists(), 5)
            accepted = json.loads((root / 'accepted.json').read_text())
            source = accepted['job_id']
            node = json.loads((root / 'node.json').read_text())
            assert (node['parent'] == accepted['service_pid']) == (mode == 'thread')
            alive, close = _observe_node(node['pid'])
            if mode == 'process':
                owner_alive, owner_close = _observe_node(node['parent'])
            (root / 'exit-service').touch()
            assert host.wait(timeout=5) == 74
            assert _await(lambda: not alive() and not owner_alive(), 5), 'owned serial search survived service exit'
        finally:
            # Only this bounded fixture is released; never kill a discovered PID.
            (root / 'release-node').touch()
            (root / 'exit-service').touch()
            if host.poll() is None:
                host.kill()
                host.wait(timeout=5)
            try:
                assert _await(lambda: not alive() and not owner_alive(), 30)
            finally:
                close()
                owner_close()
    jobs = root / 'jobs'
    source_root = jobs / source
    # The parent supervisor died; direct-process test observation is not an
    # owned-tree receipt, and the restarted service must not fabricate one.
    assert not list(source_root.glob('hpo/*/supervised-exit.json'))
    with TestClient(create_app(jobs_dir=jobs, execution_mode=mode)) as client:
        assert client.get(f'/jobs/{source}').json()['status'] == 'failed'
        saved = _bytes(source_root)
        before = client.get('/jobs').json()
        preview = client.post(f'/jobs/{source}/retry/validate', json={})
        assert preview.status_code == 200 and not preview.json()['eligible'], preview.text
        response = client.post(f'/jobs/{source}/retry', json={'idempotency_key': 'service-exit'})
        assert response.status_code == 409 and response.json()['error']['code'] == 'HPO_RECOVERY_NOT_READY'
        assert client.get('/jobs').json() == before
        assert _bytes(source_root) == saved


if __name__ == '__main__':
    _host(sys.argv[1], sys.argv[2])
