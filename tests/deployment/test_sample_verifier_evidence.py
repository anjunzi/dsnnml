"""Verifier evidence checks with real tiny ONNX inference, no service/training."""

import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import onnx  # noqa: I001 -- qualified native import order; isort: skip

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper

from dsnnml.domain.artifacts import ArtifactRef
from scripts import verify_minimal_anomaly_dataset as anomaly
from scripts import verify_minimal_cnn_dataset as cnn


def _model(anomaly_mode):
    if anomaly_mode:
        nodes = [helper.make_node('Greater', ['windows', 'threshold'], ['flag']),
                 helper.make_node('Cast', ['flag'], ['float_flag'], to=TensorProto.FLOAT),
                 helper.make_node('Concat', ['windows', 'float_flag'], ['outputs'], axis=1)]
        inputs = [helper.make_tensor_value_info('windows', TensorProto.FLOAT, ['batch', 1])]
        weights = [numpy_helper.from_array(np.array([1.], np.float32), 'threshold')]
    else:
        nodes = [helper.make_node('Identity', ['grids'], ['outputs'])]
        inputs = [helper.make_tensor_value_info('grids', TensorProto.FLOAT, ['batch', 2])]
        weights = []
    graph = helper.make_graph(nodes, 'synthetic-verifier', inputs,
        [helper.make_tensor_value_info('outputs', TensorProto.FLOAT, ['batch', 2])], weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 17)], ir_version=8)
    onnx.checker.check_model(model)
    return model.SerializeToString()


def _fixture(tmp_path, monkeypatch, anomaly_mode):
    module, component = (anomaly, 'TransformerAnomalyDetector') if anomaly_mode else (cnn, 'CNNFieldEncoder')
    path = tmp_path / 'data.npz'
    if anomaly_mode:
        np.savez(path, test_windows=np.array([0., 2.], np.float32).reshape(2, 1, 1),
                 test_labels=np.array([0, 1]), calibration_windows=np.array([0., 2.], np.float32).reshape(2, 1, 1))
        summary = dict(roc_auc=1., f1=1., precision=1., recall=1., false_positive_rate=0.)
    else:
        np.savez(path, test_grids=np.array([[2., 2.], [3., 3.]], np.float32).reshape(2, 1, 1, 2),
                 test_targets=np.array([[2., 2.], [3., 3.]], np.float32),
                 train_targets=np.array([[3., 5.], [5., 7.]], np.float32))
        summary = {}
    ref = ArtifactRef.from_local_file('synthetic', path, kind='dataset', format='npz',
                                     metadata={'synthetic': True}).to_dict()
    request = {'recipe_snapshot': {'nodes': [{'node_id': 'model', 'component': component, 'parameters': {}}]},
               'data_bindings': {'model.training_data': ref}}
    request_path = tmp_path / 'request.json'
    request_path.write_text(json.dumps(request), encoding='utf-8')
    card = {'training': {'device': 'cpu', 'split_sizes': {}},
            'evaluation': {'summary': summary, 'per_variable': {'a': {'rmse': 0.}, 'b': {'rmse': 0.}}},
            'output_variables': ['a', 'b'], 'extra': {'calibration': {
                'threshold': 1., 'quantile': .5, 'source': 'calibration_windows_only', 'sample_count': 2}}}
    calls = []
    model = _model(anomaly_mode)

    def response(body=None, content=b''):
        return SimpleNamespace(json=lambda: body, content=content, raise_for_status=lambda: None)

    class Client:
        def post(self, route, json):
            calls.append(route)
            if route == '/datasets/validate':
                return response({'valid': True})
            if route == '/model-graphs/validate':
                return response({'execution_shape': 'grid_regression', 'production_ready': True,
                    'delivery_capability': {'delivery_type': 'offline_anomaly_detector' if anomaly_mode else 'grid_regression_model'}})
            if route == '/production-orders/validate':
                return response({'submission_ready': True})
            assert route == '/production-orders'
            return response({'order_id': 'synthetic-order', 'job_id': 'synthetic-job'})

        def get(self, route):
            if route.endswith('/stages'):
                return response([{'component': component, 'execution_runtime': {'executor': 'synthetic'}}])
            if route.endswith('/card'):
                return response(card)
            if route.endswith('/model'):
                return response(content=model)
            assert route == '/jobs/synthetic-job'
            return response({'status': 'succeeded', 'summary': {'execution_shape': 'synthetic'},
                             'acceptance_status': 'not_requested'})

    @contextmanager
    def client(*args):
        yield Client(), {'transport': 'mocked-no-service'}

    monkeypatch.setattr(module, '_smoke_client' if anomaly_mode else 'smoke_client', client)
    return module, request_path, card, calls


@pytest.mark.parametrize('fault', [None, 'threshold', 'source', 'sample_count', 'quantile', 'metrics'])
def test_anomaly_recomputes_calibration_and_heldout_metrics(tmp_path, monkeypatch, fault):
    module, request, card, calls = _fixture(tmp_path, monkeypatch, True)
    if fault == 'metrics':
        card['evaluation']['summary']['f1'] = .5
    elif fault:
        card['extra']['calibration'][fault] = {'threshold': .5, 'source': 'test_windows',
                                               'sample_count': 3, 'quantile': .9}[fault]
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    if fault:
        with pytest.raises(RuntimeError, match='threshold|metrics'):
            module.verify(request, tmp_path / 'unused-jobs', 5)
    else:
        result = module.verify(request, tmp_path / 'unused-jobs', 5)
        assert result['threshold'] == 1. and result['metrics']['f1'] == 1.
        assert result['scope'] == 'synthetic smoke only; not engineering accuracy acceptance'
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}
    assert calls.count('/production-orders') == 1  # Mocked submission, never a service.


@pytest.mark.parametrize('wrong_rmse', [False, True])
def test_cnn_compares_each_output_to_training_only_mean(tmp_path, monkeypatch, wrong_rmse):
    module, request, card, calls = _fixture(tmp_path, monkeypatch, False)
    if wrong_rmse:
        card['evaluation']['per_variable']['a']['rmse'] = 1.
        with pytest.raises(RuntimeError, match='RMSE mismatch'):
            module.verify(request, tmp_path / 'unused-jobs', 5)
    else:
        result = module.verify(request, tmp_path / 'unused-jobs', 5)
        comparison = result['comparison_vs_train_mean']
        assert comparison['a']['cnn_rmse'] == comparison['b']['cnn_mae'] == 0.
        assert comparison['a']['train_mean_mae'] == 1.5
        assert comparison['b']['train_mean_rmse'] == pytest.approx(np.sqrt(12.5))
        assert len(result['onnx_sha256']) == 64
    assert calls.index('/production-orders/validate') < calls.index('/production-orders')
    assert not (tmp_path / 'unused-jobs').exists()


@pytest.mark.parametrize('module', [anomaly, cnn])
def test_cli_report_is_json_and_never_overwrites_existing_evidence(tmp_path, monkeypatch, module):
    report = tmp_path / 'report.json'
    monkeypatch.setattr(module, 'verify', lambda *args, **kwargs: {'scope': 'synthetic unit fixture'})
    monkeypatch.setattr(sys, 'argv', ['verify', '--jobs-dir', str(tmp_path / 'unused-jobs'), '--report', str(report)])
    module.main()
    original = report.read_bytes()
    assert json.loads(original) == {'scope': 'synthetic unit fixture'}
    with pytest.raises(FileExistsError):
        module.main()
    assert report.read_bytes() == original
    assert not (tmp_path / 'unused-jobs').exists()
