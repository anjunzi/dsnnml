"""Linux owned search qualification through existing production/retry HTTP."""
import json
import sys
from functools import partial

import onnx  # noqa: F401
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import NodeExecutionBackendRegistry, NodeProcessExecutionBackend
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_search_reported_terminal import _body, _bytes, _registry

pytestmark = pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux owned search contract')


def test_linux_reported_failure_resumes_batch_without_resetting_budget(tmp_path_factory):
    root = tmp_path_factory.mktemp('ls')
    jobs = root / 'jobs'
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(_registry))
    with TestClient(create_app(jobs_dir=jobs, runner=DefaultJobRunner(execution_backends=backends))) as client:
        response = client.post('/production-orders', json=_body(root / 'data.npz'))
        assert response.status_code == 202, response.text
        source = response.json()['job_id']
        done = _wait(client, source)
        assert done['status'] == 'failed' and 'owned reported terminal failure' in done['error'], done
    saved = _bytes(jobs / source)
    with TestClient(create_app(jobs_dir=jobs)) as client:
        preview = client.post(f'/jobs/{source}/retry/validate', json={})
        assert preview.status_code == 200 and preview.json()['eligible'], preview.text
        response = client.post(f'/jobs/{source}/retry', json={'idempotency_key': 'linux-owned'})
        assert response.status_code == 202, response.text
        child = response.json()['job_id']
        done = _wait(client, child)
        assert done['status'] == 'succeeded', done
        assert done['summary']['resumed_candidate']['resumed_from_batch'] == 1
        assert done['summary']['search_budget']['reserved_epochs'] == 2
        receipt = json.loads(next((jobs / source).glob('hpo/*/supervised-exit.json')).read_bytes())
        assert receipt['tree_observation']['backend'] == 'linux_subreaper'
        assert receipt['tree_observation']['active_processes'] == 0
        assert done['summary']['search_budget']['prior_elapsed_seconds'] >= receipt['elapsed_seconds_upper_bound']
        assert client.get(f'/jobs/{child}/model').status_code == 200
        before = client.get('/jobs').json()
        fork = client.post(f'/jobs/{source}/retry', json={'idempotency_key': 'second-branch'})
        assert fork.status_code == 409, fork.text
        assert client.get('/jobs').json() == before
    assert _bytes(jobs / source) == saved


def test_linux_five_generation_delivery_recovery_preserves_ancestors(tmp_path_factory):
    root = tmp_path_factory.mktemp('ld')
    jobs = root / 'jobs'
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(partial(_registry, window='publish')))
    preserved = {}
    with TestClient(create_app(jobs_dir=jobs, runner=DefaultJobRunner(execution_backends=backends))) as client:
        response = client.post('/production-orders', json=_body(root / 'data.npz'))
        assert response.status_code == 202, response.text
        source = response.json()['job_id']
        for generation in range(4):
            done = _wait(client, source)
            assert done['status'] == 'failed' and 'owned publish file failure' in done['error'], done
            preserved[source] = _bytes(jobs / source)
            if generation < 3:
                response = client.post(f'/jobs/{source}/retry', json={'idempotency_key': 'delivery-%d' % generation})
                assert response.status_code == 202, response.text
                source = response.json()['job_id']
    with TestClient(create_app(jobs_dir=jobs)) as client:
        oldest = next(iter(preserved))
        ancestor = next((jobs / oldest).glob('hpo/*/supervised-exit.json'))
        raw = ancestor.read_bytes()
        try:
            ancestor.write_bytes(b'ancestor changed')
            rejected = client.post(f'/jobs/{source}/retry', json={'idempotency_key': 'third'})
            assert rejected.status_code == 409, rejected.text
        finally:
            ancestor.write_bytes(raw)
        response = client.post(f'/jobs/{source}/retry', json={'idempotency_key': 'third'})
        assert response.status_code == 202, response.text
        done = _wait(client, response.json()['job_id'])
        assert done['status'] == 'succeeded' and done['attempt'] == 5, done
        assert done['summary']['resumed_trials'] == 1
        assert done['summary']['search_budget']['reserved_epochs'] == 1
        assert not [e for e in client.get(f"/jobs/{done['job_id']}/events").json() if e['event'] == 'epoch']
        for identifier, files in preserved.items():
            assert _bytes(jobs / identifier) == files
