"""Portable sample preparation and actual HTTP export, not synthetic Run proof."""
import hashlib
import json
import zipfile

import pytest

from scripts.prepare_sample_data import prepare


def test_relocated_pack_keeps_source_workflows_and_digests(tmp_path):
    source = tmp_path / 'first'
    original = prepare(source)
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
    target = tmp_path / 'relocated'
    relocated = prepare(target, source=source)
    assert relocated['source_dependent_workflows'] == original['source_dependent_workflows']
    assert len(relocated['samples']) == 24
    for sample in relocated['samples']:
        body = json.loads((target / sample['file']).read_text('utf-8'))
        artifacts = body['data_bindings'].values() if sample['kind'] == 'production_order' else [body['artifact']]
        assert all(target.as_uri() in a['uri'] and source.as_uri() not in a['uri'] for a in artifacts)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == h for p,h in before.items())


@pytest.mark.parametrize('metadata_absent', [False, True])
def test_real_sample_model_bundle_has_verified_bytes_not_run_authority(tmp_path, monkeypatch, metadata_absent):
    from importlib import metadata

    from dsnnml import __version__
    from scripts.build_sample_delivery import build

    version = metadata.version
    def read_version(name):
        if metadata_absent and name == 'dsnnml':
            raise metadata.PackageNotFoundError(name)
        return version(name)

    monkeypatch.setattr(metadata, 'version', read_version)
    result = build(tmp_path / 'delivery', selected=['minimal_rbf_reconstruction/production_order.local.json'])
    assert result['complete'] and result['training_executed']
    assert result['scope'] == 'selected_samples' and len(result['models']) == 1
    assert result['models'][0]['run_identity_reusable'] is False
    assert result['models'][0]['execution_device'] == 'cpu'
    root = tmp_path / 'delivery'
    with zipfile.ZipFile(root / 'sample-delivery.zip') as archive:
        assert not any('jobs/' in name or 'checkpoints/' in name or name.endswith('.sqlite3') for name in archive.namelist())
        manifest = json.loads(archive.read('delivery-manifest.json'))
        assert 'README.txt' in archive.namelist()
        assert 'data/WORKFLOWS.md' in archive.namelist()
        assert 'data/operation_workflows.json' in archive.namelist()
        assert manifest['implementation']['files']['scripts/build_sample_delivery.py']
        identity = manifest['implementation']
        assert identity['source_version'] == __version__
        assert identity['distribution_metadata_available'] == (identity['distribution_version'] is not None)
        if metadata_absent:
            assert identity['distribution_version'] is None
        assert identity['installed_distribution_matches_loaded_source_verified'] is False
        for item in manifest['files']:
            assert hashlib.sha256(archive.read(item['path'])).hexdigest() == item['sha256']
        model = manifest['models'][0]
        assert model['model'] in archive.namelist() and model['card'] in archive.namelist()
    with pytest.raises(FileExistsError):
        build(root, selected=['minimal_rbf_reconstruction/production_order.local.json'])


@pytest.mark.parametrize('fault', ['workflow', 'definition', 'missing_definition'])
def test_relocation_rejects_incompatible_source_workflow_before_output(tmp_path, fault):
    source = tmp_path / 'source'
    prepare(source)
    path = source / ('sample_catalog.json' if fault == 'workflow' else 'cnn-temporal-lstm-definition-request.json')
    if fault == 'missing_definition':
        path.unlink()
    else:
        body = json.loads(path.read_text('utf-8'))
        if fault == 'workflow':
            body['source_dependent_workflows'][0]['parent_order'] = '../outside.json'
        else:
            body['definition']['name'] = 'incompatible edited definition'
        path.write_text(json.dumps(body), encoding='utf-8')
    target = tmp_path / 'target'
    with pytest.raises(ValueError, match='workflow'):
        prepare(target, source=source)
    assert not target.exists()
