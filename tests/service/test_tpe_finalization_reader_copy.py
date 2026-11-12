"""Historical reader copy isolation; no training or execution authorization."""
import copy
from types import SimpleNamespace

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_completion as completion
from dsnnml.service import tpe_delivery_audit as audit
from dsnnml.service.order_repository import AuthorityChangedError


def records():
    shared = [True, 1, 1.0, b'bytes', None]
    actual = ({'order': {'order_id': 'order'},
               'run': {'job_id': 'root', 'status': 'failed', 'first': shared, 'again': shared}},)
    frozen = copy.deepcopy(actual)
    frozen[0]['run']['status'] = 'succeeded'
    repository = SimpleNamespace(get_run_with_order=lambda key: copy.deepcopy(actual[0]) if key == 'root' else None)
    return repository, actual, frozen


def test_builtin_reader_uses_typed_copy_and_keeps_aliases_detached(monkeypatch):
    repository, actual, frozen = records()
    generic_calls = []

    def generic(value):
        generic_calls.append(1)
        return copy.deepcopy(value)

    # Patch this call site's binding, not Python's global copy implementation.
    monkeypatch.setattr(completion, 'copy', SimpleNamespace(deepcopy=generic))
    reader = completion._FinalizationReader(repository, actual, frozen, None)
    value = reader.get_run_with_order('root')
    assert value['run']['first'] is value['run']['again']
    assert value['run']['first'] is not frozen[0]['run']['first']
    assert [type(x) for x in value['run']['first']] == [bool, int, float, bytes, type(None)]
    value['run']['first'].append('caller edit')
    frozen[0]['run']['first'].append('source edit')
    again = reader.get_run_with_order('root')
    assert again['run']['first'] == [True, 1, 1.0, b'bytes', None]
    assert reader.actual == actual
    assert generic_calls == [], 'historical builtin records used generic deepcopy dispatch'


def test_unguarded_reader_rechecks_live_authorities():
    repository, actual, frozen = records()
    reader = completion._FinalizationReader(repository, actual, frozen, None)
    actual[0]['run']['status'] = 'changed'
    with pytest.raises(AuthorityChangedError):
        reader.get_run_with_order('root')


def test_reader_rejects_unbound_run():
    reader = completion._FinalizationReader(*records(), None)
    with pytest.raises(ValueError, match='unbound Run'):
        reader.get_run_with_order('other')


def test_reader_preserves_cancellation():
    token = CancellationToken()
    reader = completion._FinalizationReader(*records(), token)
    token.request('stop observation')
    with pytest.raises(CancellationRequested):
        reader.get_run_with_order('root')


def test_reader_preserves_custom_copy_protocol():
    class Record(dict):
        def __deepcopy__(self, memo):
            value = Record(copy.deepcopy(dict(self), memo))
            value.copied = True
            return value

    repository, actual, frozen = records()
    frozen = (Record(frozen[0]),)
    reader = completion._FinalizationReader(repository, actual, frozen, None)
    result = reader.get_run_with_order('root')
    assert type(result) is Record and result.copied
    assert result is not reader.frozen[0] and reader.frozen[0] is not frozen[0]


@pytest.mark.parametrize('change', [False, True])
def test_guarded_reader_is_detached_and_retains_outer_exit_check(tmp_path, monkeypatch, change):
    repository, actual, frozen = records()
    reader = completion._FinalizationReader(repository, actual, frozen, None)
    monkeypatch.setattr(audit, '_snapshot', lambda *a, **k: (copy.deepcopy(actual), (), 'identity'))

    def operation():
        value = reader.get_run_with_order('root')
        value['run']['first'].append('caller edit')
        assert len(reader.get_run_with_order('root')['run']['first']) == 5
        if change:
            actual[0]['run']['status'] = 'changed'

    def observe():
        return audit.observe_historical_view(repository, tmp_path, 'root', reader, actual, frozen, operation)

    if change:
        with pytest.raises(ValueError, match='evidence changed'):
            observe()
        with pytest.raises(AuthorityChangedError):
            reader.get_run_with_order('root')
    else:
        observe()
        assert reader.get_run_with_order('root')['run']['status'] == 'succeeded'
    assert not audit.historical_view_is_guarded(reader)
