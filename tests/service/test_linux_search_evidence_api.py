"""Actual Linux source, read-only corruption checks and no implicit repair."""
import hashlib
import json
import sys
from concurrent.futures import Future

import onnx  # noqa: F401
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_search_reported_terminal import _bytes, reported_source as reported_source

pytestmark = pytest.mark.skipif(not sys.platform.startswith('linux'), reason='Linux persistent search contract')


@pytest.mark.parametrize('fault', ['missing_launch', 'partial_settlement', 'binding_identity',
    'response_identity', 'tree_active', 'budget_exhausted', 'time_undercharge', 'boolean_prior',
    'owner_lost_while_alive', 'journal_phase', 'windows_downgrade', 'boot_scope_changed', 'windows_cross_platform'])
def test_persistent_evidence_fault_denies_without_creating_run(reported_source, fault):
    jobs, source = reported_source
    root = jobs / source
    original = _bytes(root)
    directory = root / 'linux-search-supervision'
    attempt, = (root / 'hpo').iterdir()
    receipt = json.loads((attempt / 'supervised-exit.json').read_bytes())
    launch = json.loads((directory / 'launch.json').read_bytes())
    binding = json.loads((directory / 'binding.json').read_bytes())
    def write(path, value):
        raw = json.dumps(value, sort_keys=True).encode()
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()
    try:
        if fault == 'missing_launch':
            (directory / 'launch.json').unlink()
        elif fault == 'partial_settlement':
            (directory / 'settlement.json').write_bytes(b'{')
        elif fault == 'binding_identity':
            binding['worker'] = binding['guardian']
        elif fault == 'response_identity':
            response = json.loads((attempt / 'supervised-response.json').read_bytes())
            response['request_id'] = 'wrong-execution'
            receipt['response_sha256'] = write(attempt / 'supervised-response.json', response)
            write(directory / 'worker-response.json', response)
        elif fault == 'tree_active':
            receipt['tree_observation']['active_processes'] = 1
        elif fault == 'budget_exhausted':
            receipt['stopped_ns'] = launch['started_ns'] + 120000000000
            receipt['elapsed_seconds_upper_bound'] = 120.
        elif fault == 'time_undercharge':
            receipt['elapsed_seconds_upper_bound'] = 0.
        elif fault == 'boolean_prior':
            launch['prior_elapsed_seconds'] = False
        elif fault == 'owner_lost_while_alive':
            receipt['reason'] = 'owner_lost'
        elif fault == 'journal_phase':
            state = json.loads((attempt / 'search-state.json').read_bytes())
            state['phase'] = 'completed'
            receipt['journal_sha256'] = write(attempt / 'search-state.json', state)
            receipt['journal_size_bytes'] = (attempt / 'search-state.json').stat().st_size
            receipt['journal_phase'] = 'completed'
        elif fault == 'windows_downgrade':
            receipt['schema_version'] = '1.2'
        elif fault == 'boot_scope_changed':
            from dsnnml.service.pod_process_identity import _digest
            binding['worker']['identity']['scope']['boot_id'] = '00000000-0000-0000-0000-000000000000'
            binding['worker']['sha256'] = _digest(binding['worker']['identity'])
        elif fault == 'windows_cross_platform':
            # A structurally valid foreign-platform receipt still is not a
            # Linux supervisor observation, even with coherent content hashes.
            keys = {'kind', 'request_id', 'run_id', 'node_id', 'execution_fingerprint', 'attempt',
                'elapsed_seconds_upper_bound', 'journal_sha256', 'journal_size_bytes', 'journal_phase',
                'recovery_authorized', 'request_sha256'}
            receipt = {key: receipt[key] for key in keys}
            receipt.update(schema_version='1.3', scope='owned_node_process_terminal_without_response',
                exitcode=23, reported_outcome='unreported', request_size_bytes=len((attempt / 'supervised-request.json').read_bytes()),
                tree_observation=dict(backend='windows_job_object', active_processes=0, total_processes=1,
                    child_pid=binding['worker']['identity']['pid'], supervisor_pid=binding['guardian']['identity']['pid'], exitcode=23))
        if fault == 'windows_cross_platform':
            write(attempt / 'supervised-exit.json', receipt)
        elif fault not in {'missing_launch', 'partial_settlement'}:
            receipt['launch_sha256'] = write(directory / 'launch.json', launch)
            binding['launch_sha256'] = receipt['launch_sha256']
            receipt['binding_sha256'] = write(directory / 'binding.json', binding)
            write(attempt / 'supervised-exit.json', receipt)
            write(directory / 'settlement.json', receipt)
        saved = _bytes(root)
        with TestClient(create_app(jobs_dir=jobs)) as client:
            before = client.get('/jobs').json()
            preview = client.post(f'/jobs/{source}/retry/validate', json={})
            assert preview.status_code == 200 and not preview.json()['eligible'], preview.text
            response = client.post(f'/jobs/{source}/retry', json={'idempotency_key': fault})
            assert response.status_code == 409, response.text
            assert client.get('/jobs').json() == before
        assert _bytes(root) == saved
    finally:
        for name, raw in original.items():
            (root / name).write_bytes(raw)


def test_queue_change_denied_before_import_and_claim_is_preserved(reported_source, monkeypatch):
    from dsnnml.service.order_repository import ProductionOrderRepository
    jobs, source = reported_source
    receipt = next((jobs / source).glob('hpo/*/supervised-exit.json'))
    original = receipt.read_bytes()
    with TestClient(create_app(jobs_dir=jobs)) as client:
        queued = []
        def hold(function, *args):
            queued.append((function, args))
            return Future()
        with monkeypatch.context() as boundary:
            boundary.setattr(client.app.state.manager._pool, 'submit', hold)
            response = client.post(f'/jobs/{source}/retry', json={'idempotency_key': 'queued'})
        assert response.status_code == 202, response.text
        child = response.json()['job_id']
        replay = client.post(f'/jobs/{source}/retry', json={'idempotency_key': 'queued'})
        assert replay.status_code == 202 and replay.json()['job_id'] == child and replay.json()['idempotent_replay'], replay.text
        repo = ProductionOrderRepository(jobs)
        record = repo.get_run_with_order(child)['run']
        claim = record.pop('linux_search_retry_claim')
        repo.upsert_run(record)
        assert repo.get_run_with_order(child)['run']['linux_search_retry_claim'] == claim
        try:
            receipt.write_bytes(b'changed after queue')
            saved = _bytes(jobs / source)
            function, args = queued.pop()
            function(*args)
            done = _wait(client, child)
            assert done['status'] == 'failed', done
            assert not list((jobs / child).glob('hpo/*/trial-*'))
            assert _bytes(jobs / source) == saved
        finally:
            receipt.write_bytes(original)
