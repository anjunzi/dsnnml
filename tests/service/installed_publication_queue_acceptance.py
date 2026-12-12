"""Explicit queued HTTP recovery acceptance; synthetic SDK boundary, no MinIO."""

import json
import sqlite3
from contextlib import closing
from copy import deepcopy
from threading import Event

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_service import S3PublicationService
from tests.service.http_acceptance_support import wait_for_job
from tests.service.installed_publication_budget_acceptance import files, setup, submit_failed
from tests.service.s3_memory_support import MemoryS3


class GatedS3(MemoryS3):
    """Hold one independent publisher at the external SDK boundary only."""

    def __init__(self):
        super().__init__()
        self.armed = False
        self.entered = Event()
        self.release = Event()
        self.reads = []

    def put_object(self, **request):
        if self.armed and request['Key'].endswith('/model.onnx'):
            self.armed = False
            self.entered.set()
            assert self.release.wait(20), 'synthetic SDK barrier was not released'
        return super().put_object(**request)

    def get_object(self, **request):
        self.reads.append(request['Key'])
        return super().get_object(**request)


def verify_file(root, *, fault='file'):
    assert fault in {'file', 'parent'}
    config, _, unused, body, runner = setup(root)
    unused.store.close()
    sdk = GatedS3()
    outputs = S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=sdk))
    jobs = root / 'jobs'
    result = dict(case='queued_' + fault + '_changed', status='failed', storage='SDK simulation',
                  http='TestClient', retry_training=False)
    try:
        with TestClient(create_app(jobs_dir=jobs, runner=runner, max_workers=1, s3_outputs=outputs)) as api:
            job_id, failed = submit_failed(api, body)
            assert set(failed['publication']['objects']) == {'model'}
            source = jobs / job_id
            original = files(source)
            original_model = (source / 'onnx/blackbox_step.onnx').read_bytes()
            with (root / 'original-model.onnx').open('xb') as stream:
                stream.write(original_model)
            root_key = next(k for k in sdk.objects if k.endswith('/model.onnx'))
            root_prefix = root_key.split('/objects/', 1)[0] + '/'
            result.update(root_job_id=job_id, original_files=original)
            control = deepcopy(body)
            control.update(name='Independent queue holder', idempotency_key='queue-holder')
            sdk.armed = True
            try:
                response = api.post('/production-orders', json=control)
                assert response.status_code == 202, response.text
                holder = response.json()['job_id']
                result['holder_job_id'] = holder
                assert holder != job_id and sdk.entered.wait(30), 'control did not reach SDK barrier'
                assert api.get(f'/jobs/{holder}').json()['status'] == 'running'
                retry = api.post(f'/jobs/{job_id}/retry', json={'idempotency_key': 'queued-' + fault})
                assert retry.status_code == 202, retry.text
                child = retry.json()['job_id']
                queued = api.get(f'/jobs/{child}').json()
                assert queued['status'] == 'pending', queued
                assert queued['publication']['publication_only'] is True
                result.update(retry_job_id=child, queued_public=queued)
                reads = [k for k in sdk.reads if k.startswith(root_prefix)]
                puts = [k for k in sdk.puts if k.startswith(root_prefix)]
                # Fault injection only: never use a generic writer to "repair"
                # authoritative history. Both targets were created in this call.
                if fault == 'file':
                    (source / 'onnx/blackbox_step.onnx').write_bytes(b'new-synthetic-corruption')
                    root_after_fault = failed
                else:
                    repository = ProductionOrderRepository(jobs)
                    with closing(sqlite3.connect(repository.db_path, timeout=5)) as connection, connection:
                        row = connection.execute('SELECT status_json FROM training_runs WHERE job_id = ?', (job_id,)).fetchone()
                        original_record = row[0]
                        with (root / 'original-parent-status.json').open('x', encoding='utf-8') as stream:
                            stream.write(original_record)
                        corrupt = json.loads(original_record)
                        corrupt['error'] = 'new synthetic ancestor corruption'
                        cursor = connection.execute('UPDATE training_runs SET status_json = ? WHERE job_id = ? AND status_json = ?',
                                                    (json.dumps(corrupt), job_id, original_record))
                        assert cursor.rowcount == 1
                    root_after_fault = api.get(f'/jobs/{job_id}').json()
                    assert root_after_fault == dict(failed, error='new synthetic ancestor corruption')
                changed = files(source)
                assert [k for k in original if original[k] != changed[k]] == (
                    ['onnx/blackbox_step.onnx'] if fault == 'file' else [])
                (root / 'windows.parquet').rename(root / 'unavailable.parquet')
                assert api.get(f'/jobs/{child}').json()['status'] == 'pending'
            finally:
                sdk.release.set()
            holder_done = wait_for_job(api, holder)
            assert holder_done['status'] == 'succeeded', holder_done
            refused = wait_for_job(api, child)
            result['terminal_public'] = refused
            assert refused['status'] == refused['publication']['status'] == 'failed', refused
            assert refused['started_at'] is None, refused
            assert refused['error'] == 'S3_PUBLICATION_FAILED', refused
            assert refused['publication']['objects'] == failed['publication']['objects']
            assert [k for k in sdk.reads if k.startswith(root_prefix)] == reads
            assert [k for k in sdk.puts if k.startswith(root_prefix)] == puts
            assert sdk.objects[root_key] == original_model
            assert files(source) == changed and (root / 'original-model.onnx').read_bytes() == original_model
            assert not (jobs / child / 'onnx').exists() and not (jobs / child / 'checkpoints').exists()
            assert api.get(f'/jobs/{job_id}').json() == root_after_fault
            retry_again = api.post(f'/jobs/{child}/retry', json={'idempotency_key': 'still-corrupt'})
            assert retry_again.status_code == 409, retry_again.text
            assert len(api.get('/jobs').json()['jobs']) == 3
            assert all(x not in api.get('/jobs').text for x in ('intent_json', 's3_publication_execution'))
        with TestClient(create_app(jobs_dir=jobs, s3_outputs=outputs)) as api:
            reopened = api.get(f'/jobs/{child}').json()
            assert reopened == refused, reopened
            assert api.get(f'/jobs/{job_id}').json() == root_after_fault
            assert api.post(f'/jobs/{child}/retry', json={'idempotency_key': 'reopened-corrupt'}).status_code == 409
            assert len(api.get('/jobs').json()['jobs']) == 3
        assert files(source) == changed and sdk.objects[root_key] == original_model
        result.update(status='passed', root_epochs=1, holder_epochs=1, retry_epochs=0,
                      retry_again_http=409, reopened_retry_http=409, original_bytes_retained=True,
                      no_new_source_get_or_put=True, source_after_fault=changed)
        return result
    finally:
        sdk.release.set()
        outputs.store.close()
        with (root / 'queue-acceptance.json').open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2)
