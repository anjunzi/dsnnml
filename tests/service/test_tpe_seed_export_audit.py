"""Synthetic proof callback, real byte/record/identity guards; no training."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.tpe_delivery_audit import audit_scope
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_audit import reuse_seeded_export_read
from tests.service.test_tpe_seed_root_execution import registered_root


def fixture(tmp_path):
    repository = registered_root(tmp_path)
    order = repository.get_run_with_order('run')['order']
    context = prepare_seeded_tpe_order(order, tmp_path / 'run', 'run')['context']
    request = NodeExecutionRequest('run:stage-1:cnn', context.envelope, context.runtime)
    reserved = dict(phase='reserved', run_id='run', delivery_authorized=False)
    return repository, request, order, reserved


@pytest.mark.parametrize('change', ['none', 'bytes', 'record', 'data', 'cancel'])
def test_export_read_reuses_only_unchanged_observation(tmp_path, change):
    repo, request, order, reserved = fixture(tmp_path)
    artifact = tmp_path / 'run' / 'proof-bytes'
    artifact.write_bytes(b'original')
    calls, token = [], CancellationToken()

    @reuse_seeded_export_read
    def inspect(*args, cancellation_token=None, **kwargs):
        if cancellation_token:
            cancellation_token.raise_if_requested('synthetic full proof')
        calls.append(True)
        return {'detached': [1], 'numerical_proof': False}

    @audit_scope
    def observe():
        kwargs = dict(_read_only=True, cancellation_token=token)
        value = inspect(repo, request, order, reserved, **kwargs)
        value['detached'].append(2)
        if change == 'bytes':
            artifact.write_bytes(b'modified')
        elif change == 'record':
            repo.upsert_run({**repo.get_run('run'), 'note': 'changed'})
        elif change == 'data':
            path = tmp_path / 'data.npz'
            raw = path.read_bytes()
            path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
        elif change == 'cancel':
            token.request('cancel read')
        if change == 'none':
            assert inspect(repo, request, order, reserved, **kwargs) == {'detached': [1], 'numerical_proof': False}
        else:
            with pytest.raises(CancellationRequested if change == 'cancel' else ValueError):
                inspect(repo, request, order, reserved, **kwargs)
    observe()
    assert len(calls) == 1
    if change == 'none':
        inspect(repo, request, order, reserved, _read_only=True)
        assert len(calls) == 2  # A new observation must reprove numerics.


@pytest.mark.parametrize('mode', [{}, {'_read_only': False}, {'_read_only': True, 'uncommitted': True}])
def test_export_write_and_uncertain_paths_never_reuse(tmp_path, mode):
    args = fixture(tmp_path)
    calls = []
    @reuse_seeded_export_read
    def inspect(*args, **kwargs):
        calls.append(True)
        return {}
    @audit_scope
    def observe():
        inspect(*args, **mode)
        inspect(*args, **mode)
    observe()
    assert len(calls) == 2


def test_export_read_binds_claim_arguments_and_optional_guard(tmp_path, monkeypatch):
    args = fixture(tmp_path)
    calls = []
    @reuse_seeded_export_read
    def inspect(*args, **kwargs):
        calls.append(kwargs.get('_publication_claim'))
        return {}
    @audit_scope
    def observe():
        for claim in ({'phase': 'a'}, {'phase': 'b'}, {'phase': 'b'}):
            inspect(*args, _read_only=True, _publication_claim=claim)
    observe()
    assert len(calls) == 2
    monkeypatch.setattr('dsnnml.service.tpe_delivery_audit._MAX_ENTRIES', 1)
    observe()
    assert len(calls) == 5  # Optional guard failure runs all full validators.
