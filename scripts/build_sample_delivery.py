"""Build actual tiny CPU models through local HTTP handlers and a portable ZIP.

No listener, remote service, fabricated parent identity or recovery credentials.
Generated Run storage stays outside the exported allowlist for local diagnostics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import zipfile
from io import BytesIO
from pathlib import Path

from scripts.prepare_sample_data import prepare

PORTABLE_README = '''DSNNML 最小合成数据和模型交付包

这是测试样例，不是精度验收或生产批准。请先核对 delivery-manifest.json 中的文件 SHA-256。
解压后，data 中请求的 file URI 仍指向生成机器，不能直接提交。
在已安装匹配 DSNNML 的环境中执行（输出目录必须不存在）：
python -m scripts.prepare_sample_data --source /path/to/unpacked/data --output-dir /path/to/prepared
再使用新目录中的请求文件。运行服务必须能访问这些文件；远程调用请按数据接入规范重新绑定 URI。

models 下 ONNX 可使用 ONNX Runtime；bundle 需按各自 manifest.json 的格式和组件执行器加载，
不是所有模型都能当作 ONNX 推理。模型卡中的 Run ID 仅供溯源，不能作为本机已有 Run 或恢复资格。
CNN 来源工作流需要先在当前服务创建真实父 Run，不能复用此包中的旧 Run ID。
此包不包含训练检查点、服务数据库、停止凭据或部署环境。
Python、应用依赖随另行交付的运行镜像提供。FMU 暂缓；目标 Ubuntu/GPU 尚未验收。
'''


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def _submit(client, body):
    preview = client.post('/production-orders/validate', json=body)
    if preview.status_code != 200 or not preview.json().get('submission_ready'):
        raise RuntimeError('sample preflight failed: ' + preview.text)
    response = client.post('/production-orders', json=body)
    if response.status_code != 202:
        raise RuntimeError('sample submission failed: ' + response.text)
    job = response.json()['job_id']
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        response = client.get('/jobs/' + job)
        response.raise_for_status()
        state = response.json()
        if state['status'] == 'succeeded':
            return job
        if state['status'] in {'failed', 'canceled'}:
            raise RuntimeError('sample Run failed: ' + json.dumps(state, ensure_ascii=False))
        time.sleep(.1)
    client.post('/jobs/' + job + '/cancel', json={'reason': 'sample delivery deadline'})
    raise TimeoutError('sample delivery timed out: ' + job)


def _save_model(client, root, key, body, job):
    import onnx
    card = client.get('/jobs/' + job + '/card')
    card.raise_for_status()
    fmt = body['requested_delivery_format']
    if fmt not in {'onnx', 'bundle'}:
        raise ValueError('sample delivery supports only ONNX or bundle; FMU deferred')
    model = client.get('/jobs/' + job + ('/bundle' if fmt == 'bundle' else '/model'))
    model.raise_for_status()
    if fmt == 'onnx':
        onnx.checker.check_model(onnx.load_from_string(model.content))
    else:
        with zipfile.ZipFile(BytesIO(model.content)) as archive:
            if archive.testzip() is not None or 'manifest.json' not in archive.namelist():
                raise ValueError('invalid sample bundle')
    folder = root / 'models' / key
    folder.mkdir(parents=True, exist_ok=False)
    filename = 'model.onnx' if fmt == 'onnx' else 'model.bundle.zip'
    with (folder / filename).open('xb') as stream:
        stream.write(model.content)
    _write(folder / 'card.json', card.json())
    return dict(sample=key,source_job_id=job,model=(folder/filename).relative_to(root).as_posix(),
        card=(folder/'card.json').relative_to(root).as_posix(),execution_device='cpu',
        components=[n['component'] for n in body['recipe_snapshot']['nodes']],
        run_identity_reusable=False,synthetic=True,accuracy_qualification=False)


def build(output_dir, *, selected=None):
    """Fresh output only. Full mode has 19 base orders plus 3 source workflows.

    The image order requires Linux; full mode is not a Windows qualification.
    """
    from fastapi.testclient import TestClient

    from dsnnml.domain.component_registry import component_catalog
    from dsnnml.service.app import create_app
    from scripts.prepare_cnn_temporal_requests import build_requests
    root = Path(output_dir).absolute()
    root.mkdir(parents=True, exist_ok=False)
    root = root.resolve(strict=True)
    result = dict(schema_version='1.0',complete=False,synthetic=True,training_executed=False,
        scope='selected_samples' if selected is not None else 'base_orders_and_cnn_source_workflows',
        models=[],files=[],supported_components=sorted(c.component for c in component_catalog(status='production')),
        limitations=['Synthetic smoke models, not accuracy or production approval.',
                    'Run IDs are provenance only; never import them as live Run/recovery authority.',
                    'Does not cover every fine-tuning, search, recovery, analysis or GPU variant.',
                    'FMU excluded; no target Ubuntu/GPU qualification.'])
    try:
        from importlib.metadata import PackageNotFoundError, version

        from dsnnml import __version__

        # A source-only checkout can run with its dependencies already
        # present, without installed DSNNML distribution metadata. Keep
        # that absence explicit; a version string is not source identity.
        try:
            distribution_version = version('dsnnml')
        except PackageNotFoundError:
            distribution_version = None
        code_root = Path(__file__).resolve().parents[1]
        result['implementation'] = dict(distribution_version=distribution_version,
            distribution_metadata_available=distribution_version is not None,
            source_version=__version__, installed_distribution_matches_loaded_source_verified=False,
            files={p.relative_to(code_root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                   for folder in ('dsnnml', 'scripts') for p in sorted((code_root/folder).rglob('*.py'))})
        catalog = prepare(root / 'data')
        entries = [s for s in catalog['samples'] if s['kind']=='production_order']
        if selected is not None:
            if not selected or len(selected)!=len(set(selected)) or set(selected)-{s['file'] for s in entries}:
                raise ValueError('select existing distinct production samples')
            entries = [s for s in entries if s['file'] in selected]
        jobs = {}
        with TestClient(create_app(jobs_dir=root / '_runs')) as client:
            for entry in entries:
                body = _json(root / 'data' / entry['file'])
                if body['device'] != 'cpu':
                    raise ValueError('sample delivery is CPU-only')
                result['training_executed'] = True
                job = _submit(client, body)
                jobs[entry['file']] = job
                key = Path(entry['file']).parent.name + '-' + Path(entry['file']).stem
                result['models'].append(_save_model(client, root, key, body, job))
                print('delivered ' + key, flush=True)
            if selected is None:
                for workflow in catalog['source_dependent_workflows']:
                    parent = jobs[workflow['parent_order']]
                    temporal = _json(root/'data'/workflow['source_validation_request'])
                    preview = client.post('/jobs/'+parent+'/cnn-temporal-source/validate', json=temporal)
                    if preview.status_code!=200 or not preview.json().get('valid'):
                        raise RuntimeError('CNN source validation failed: '+preview.text)
                    definition = client.post('/component-definitions/validate',
                        json=_json(root/'data'/workflow['definition_validation_request']))
                    if definition.status_code!=200 or not definition.json().get('valid'):
                        raise RuntimeError('LSTM definition invalid: '+definition.text)
                    body = build_requests(temporal, preview.json(), definition.json()['definition'])['production-order.json']
                    job = _submit(client, body)
                    key = 'cnn-temporal-'+str(workflow['spatial_dimension'])+'d'
                    result['models'].append(_save_model(client, root, key, body, job))
                    print('delivered '+key, flush=True)
        result['delivered_components'] = sorted({c for m in result['models'] for c in m['components']})
        if selected is None and result['delivered_components']!=result['supported_components']:
            raise ValueError('production component coverage changed; update sample catalog')
        # Include only data and downloaded public deliverables, never _runs.
        for folder in ('data','models'):
            for path in sorted((root/folder).rglob('*')):
                if path.is_symlink():
                    raise ValueError('linked sample export rejected')
                if path.is_file():
                    result['files'].append(dict(path=path.relative_to(root).as_posix(),size=path.stat().st_size,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        result['complete'] = True
        with (root/'README.txt').open('x', encoding='utf-8') as stream:
            stream.write(PORTABLE_README)
        raw_readme = (root/'README.txt').read_bytes()
        result['files'].append(dict(path='README.txt', size=len(raw_readme), sha256=hashlib.sha256(raw_readme).hexdigest()))
        with zipfile.ZipFile(root/'sample-delivery.zip','x',compression=zipfile.ZIP_DEFLATED) as archive:
            for item in result['files']:
                raw=(root/item['path']).read_bytes()
                if hashlib.sha256(raw).hexdigest()!=item['sha256']:
                    raise ValueError('sample changed while archiving')
                archive.writestr(item['path'],raw)
            archive.writestr('delivery-manifest.json',json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8'))
        _write(root/'delivery-manifest.json', result)
        return result
    except Exception as exc:
        result['complete']=False
        result['error']=str(exc)
        _write(root/'failure-report.json',result)
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',required=True,type=Path)
    parser.add_argument('--sample',action='append',help='Select a catalog production file; omit for the full base pack')
    args=parser.parse_args()
    from scripts.grpc_process_policy import configure_standalone_linux_grpc
    configure_standalone_linux_grpc()
    import torch
    torch.set_num_threads(1)
    result=build(args.output_dir,selected=args.sample)
    print(json.dumps(dict(complete=result['complete'],models=len(result['models']),scope=result['scope'])))


if __name__=='__main__':
    main()
