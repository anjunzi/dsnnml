"""No phase-based downgrade after a valid recovery was queued."""
from concurrent.futures import Future
import json
import os

import onnx  # noqa: F401
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_search_exit_authority import owned_failure as owned_failure

pytestmark = pytest.mark.skipif(os.name != 'nt', reason='existing owned Windows HPO receipt contract')


def test_queued_source_cannot_downgrade_to_terminal_without_receipt(owned_failure, monkeypatch):
    _, original_manager, source = owned_failure
    root = original_manager.jobs_dir / source
    attempt, = (root / 'hpo').iterdir()
    pointer, receipt = attempt / 'search-state.json', attempt / 'supervised-exit.json'
    original, saved_receipt = pointer.read_bytes(), receipt.read_bytes()
    with TestClient(create_app(jobs_dir=original_manager.jobs_dir)) as client:
        queue = []
        def hold(function, *args):
            queue.append((function, args))
            return Future()
        with monkeypatch.context() as boundary:
            boundary.setattr(client.app.state.manager._pool, 'submit', hold)
            response = client.post(f'/jobs/{source}/retry', json={'idempotency_key': 'terminal-downgrade'})
        assert response.status_code == 202, response.text
        target = response.json()['job_id']
        try:
            state = json.loads(original)
            state['phase'] = 'failed'
            pointer.write_text(json.dumps(state), encoding='utf-8')
            receipt.rename(attempt / 'held-receipt.json')
            before = {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            function, args = queue.pop()
            function(*args)
            result = _wait(client, target)
            assert result['status'] == 'failed' and 'verified supervision' in result['error'], result
            assert not list((original_manager.jobs_dir / target).glob('hpo/*/trial-*'))
            assert not [event for event in client.get(f'/jobs/{target}/events').json() if event['event'] == 'epoch']
            assert before == {str(p): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            assert client.get(f'/jobs/{target}/model').status_code == 409
        finally:
            pointer.write_bytes(original)
            (attempt / 'held-receipt.json').rename(receipt)
            assert receipt.read_bytes() == saved_receipt
