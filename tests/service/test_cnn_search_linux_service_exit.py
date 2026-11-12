"""Real owned service death with a surviving Linux search guardian."""
import json
import os
from pathlib import Path
import subprocess
import sys

import onnx  # noqa: F401
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_search_reported_terminal import _body, _bytes
from tests.service.test_pod_service_exit_lifecycle import _await, _observe_node

pytestmark = pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux guardian owner loss')


@pytest.mark.parametrize('mode', ['thread', 'process'])
def test_service_loss_is_settled_by_original_guardian_before_retry(tmp_path_factory, mode):
    root = tmp_path_factory.mktemp('lg')
    (root / 'deep-descendants').touch()
    (root / 'order.json').write_text(json.dumps(_body(root / 'data.npz')))
    watched = []
    with (root / 'host.log').open('wb') as log:
        host = subprocess.Popen([sys.executable, '-B', '-m', 'tests.service.test_cnn_search_service_exit', str(root), mode],
                                stdout=log, stderr=log)
        try:
            assert _await(lambda: (root / 'node.json').exists() or host.poll() is not None, 45)
            assert host.poll() is None, (root / 'host.log').read_text(errors='replace')
            assert _await(lambda: (root / 'accepted.json').exists(), 5)
            source = json.loads((root / 'accepted.json').read_text())['job_id']
            directory = root / 'jobs' / source / 'linux-search-supervision'
            binding = json.loads((directory / 'binding.json').read_text())
            launch = json.loads((directory / 'launch.json').read_text())
            for identity in (binding['guardian'], binding['worker']):
                watched.append(_observe_node(identity['identity']['pid']))
            for depth in range(3):
                watched.append(_observe_node(int((root / ('descendant-%d.pid' % depth)).read_text())))
            if mode == 'process':
                watched.append(_observe_node(launch['owner']['identity']['pid']))
            (root / 'exit-service').touch()
            assert host.wait(timeout=5) == 74
            assert _await(lambda: all(not alive() for alive, _ in watched), 5)
            assert (directory / 'settlement.json').is_file()
            settlement = json.loads((directory / 'settlement.json').read_bytes())
            assert settlement['tree_observation']['reaped_processes'] == 4
        finally:
            (root / 'release-node').touch()
            (root / 'exit-service').touch()
            if host.poll() is None:
                host.kill()
                host.wait(timeout=5)
            assert _await(lambda: all(not alive() for alive, _ in watched), 30)
            for _, close in watched:
                close()
    jobs = root / 'jobs'
    with TestClient(create_app(jobs_dir=jobs, execution_mode=mode)) as client:
        assert client.get(f'/jobs/{source}').json()['status'] == 'failed'
        saved = _bytes(jobs / source)
        response = client.post(f'/jobs/{source}/retry', json={'idempotency_key': 'owner-loss'})
        assert response.status_code == 202, response.text
        done = _wait(client, response.json()['job_id'])
        assert done['status'] == 'succeeded', done
        assert done['summary']['resumed_candidate']['resumed_from_batch'] == 1
        assert _bytes(jobs / source) == saved
