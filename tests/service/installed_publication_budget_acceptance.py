"""Explicit installed CPU/HTTP budget qualification; SDK simulation, not MinIO.

No pytest dependency, no network, and no modification of existing task data.
Each scenario creates one one-epoch synthetic source in a new directory.
"""

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import onnx
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository, _fingerprint
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_config import load_publication_config
from dsnnml.service.s3_publication_intent import (
    MANIFEST_BUDGET_BYTES,
    S3PublicationIntentError,
    freeze_publication_intent,
)
from dsnnml.service.s3_publication_service import S3PublicationService
from tests.service.http_acceptance_support import wait_for_job
from tests.service.lstm_acceptance_support import snapshot_request
from tests.service.s3_memory_support import MemoryS3


def config_at(root, *, budget=None):
    raw = json.loads((Path(__file__).resolve().parents[2] / 'contracts/examples/s3-publication-service.json').read_bytes())
    if budget is not None:
        raw['profile'].update(max_object_bytes=32768, max_publication_bytes=budget)
    path = root / 'output.json'
    with path.open('x', encoding='utf-8') as stream:
        json.dump(raw, stream)
    return load_publication_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def setup(root, *, budget=None):
    assert sys.platform == 'linux' and sys.version_info[:3] == (3, 8, 20)
    root.mkdir()
    config = config_at(root, budget=budget)
    sdk = MemoryS3()
    outputs = S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=sdk))
    body = snapshot_request(root)
    body['data_bindings']['network.training_data'] = ArtifactRef.from_local_file(
        'lstm-windows', root / 'windows.parquet', kind='dataset', format='parquet', version='synthetic-v1',
        metadata={'contract_id': 'timeseries-supervised-v1'}).to_dict()
    body['recipe_snapshot']['nodes'][0]['parameters']['epochs'] = 1
    body.update(initialization_policy='fresh', device='cpu')
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry('LSTMBlackbox'))
    return config, sdk, outputs, body, runner


def submit_failed(api, body):
    preflight = api.post('/production-orders/validate', json=body)
    assert preflight.status_code == 200 and preflight.json()['submission_ready'], preflight.text
    response = api.post('/production-orders', json=body)
    assert response.status_code == 202, response.text
    job_id = response.json()['job_id']
    failed = wait_for_job(api, job_id)
    assert failed['status'] == failed['publication']['status'] == 'failed', failed
    return job_id, failed


def files(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file() and p.name != 'status.json'}


def no_intent(root):
    config, sdk, outputs, body, runner = setup(root, budget=32768)
    jobs = root / 'jobs'
    with TestClient(create_app(jobs_dir=jobs, runner=runner, s3_outputs=outputs)) as api:
        job_id, failed = submit_failed(api, body)
        source = jobs / job_id
        roles = {'model': 'onnx/blackbox_step.onnx', 'model_card': 'card.json'}
        payloads = {k: (source / v).read_bytes() for k, v in roles.items()}
        assert all(0 < len(v) <= 32768 for v in payloads.values())
        onnx.checker.check_model(payloads['model'])
        assert json.loads(payloads['model_card'])['acceptance'] == failed['acceptance']
        required = sum(len(v) for v in payloads.values()) + MANIFEST_BUDGET_BYTES
        assert required > 32768
        record = ProductionOrderRepository(jobs).get_run_with_order(job_id)
        args = dict(source_root=source.absolute(), source_run_id=job_id, order_id=record['order']['order_id'],
                    order_checksum='sha256:' + _fingerprint(record['order']), files=roles)
        try:
            freeze_publication_intent(config=config, **args)
        except S3PublicationIntentError as exc:
            assert 'intent rejected' in str(exc)
        else:
            raise AssertionError('insufficient budget accepted')
        # Independent paired control isolates the budget guard: same exact source,
        # only sufficient budget; never registered on the service or uploaded.
        enough = replace(config, profile=replace(config.profile, max_publication_bytes=required))
        intent = freeze_publication_intent(config=enough, **args)
        assert json.loads(intent.payload)['total_source_bytes'] == required - MANIFEST_BUDGET_BYTES
        original = files(source)
        assert not sdk.puts and failed['publication']['objects'] == {}
        preview = api.post(f'/jobs/{job_id}/retry/validate', json={})
        assert preview.status_code == 200 and not preview.json()['eligible'], preview.text
        refused = api.post(f'/jobs/{job_id}/retry', json={'idempotency_key': 'no-intent'})
        assert refused.status_code == 409, refused.text
        assert len(api.get('/jobs').json()['jobs']) == 1
        assert api.get(f'/jobs/{job_id}').json() == failed
        assert files(source) == original and not sdk.puts
    with TestClient(create_app(jobs_dir=jobs)) as api:
        reopened = api.get(f'/jobs/{job_id}').json()
        assert reopened['publication'] == failed['publication']
        assert api.post(f'/jobs/{job_id}/retry', json={'idempotency_key': 'no-intent-reopen'}).status_code == 409
        assert len(api.get('/jobs').json()['jobs']) == 1
    assert files(source) == original
    assert ProductionOrderRepository(jobs).get_run_with_order(job_id) == record
    outputs.store.close()
    return dict(case='budget_exhausted_before_intent', status='passed', root_job_id=job_id,
                required_bytes=required, budget=32768, retry_http=409, reopen_retry_http=409,
                training_epochs=1, retry_training=False, remote_puts=0, original_files=original)


def changed_budget(root):
    config, sdk, outputs, body, runner = setup(root)
    jobs = root / 'jobs'
    with TestClient(create_app(jobs_dir=jobs, runner=runner, s3_outputs=outputs)) as api:
        job_id, failed = submit_failed(api, body)
        assert set(failed['publication']['objects']) == {'model'}
    source = jobs / job_id
    original, puts = files(source), list(sdk.puts)
    (root / 'windows.parquet').rename(root / 'unavailable.parquet')
    rejections = []
    for delta in (-1, 1):
        # Deliberately retain the original config digest while changing the
        # in-memory profile: the pinned original profile must also be rechecked.
        altered = replace(config, profile=replace(config.profile,
            max_publication_bytes=config.profile.max_publication_bytes + delta))
        altered_outputs = S3PublicationService(altered, S3RemoteArtifactStore(altered.profile, client=sdk))
        try:
            with TestClient(create_app(jobs_dir=jobs, s3_outputs=altered_outputs)) as api:
                response = api.post(f'/jobs/{job_id}/retry', json={'idempotency_key': 'budget-' + str(delta)})
                assert response.status_code == 409, response.text
                assert len(api.get('/jobs').json()['jobs']) == 1
                assert api.get(f'/jobs/{job_id}').json() == failed
                rejections.append(dict(delta=delta, status=response.status_code, response=response.json()))
        finally:
            altered_outputs.store.close()
        assert sdk.puts == puts and files(source) == original
    # Original config is a causal positive control, not a fresh training run.
    # Missing input and exact original bytes prove this is publication-only.
    with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
        response = api.post(f'/jobs/{job_id}/retry', json={'idempotency_key': 'original-budget'})
        assert response.status_code == 202, response.text
        child = response.json()['job_id']
        succeeded = wait_for_job(api, child)
        assert succeeded['status'] == 'succeeded', succeeded
        assert succeeded['publication']['publication_only'] is True
        assert succeeded['summary'] == failed['summary'] and succeeded['acceptance'] == failed['acceptance']
        assert files(source) == original and not (jobs / child / 'onnx').exists()
        assert sum(k.endswith('model.onnx') for k in sdk.puts) == 1
        assert len(sdk.objects) == 3 and len(api.get('/jobs').json()['jobs']) == 2
    outputs.store.close()
    return dict(case='changed_original_budget', status='passed', root_job_id=job_id, retry_job_id=child,
                rejection_cases=rejections, original_budget=config.profile.max_publication_bytes,
                training_epochs=1, retry_training=False, source_input_unavailable=True, original_files=original)
