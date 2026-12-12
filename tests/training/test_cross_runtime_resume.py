"""Opt-in, same-host synthetic migration at the existing Trainer/checkpoint seam.

Set DSNNML_MIGRATION_SOURCE_PYTHON to the owned source interpreter. This does not
install packages, load historical jobs, grant HTTP recovery or change contracts.
"""
import json
import os
import subprocess
from pathlib import Path

import pytest
import torch

from tests.training.runtime_resume_worker import Capture, data_identity, hashes, setup


@pytest.mark.skipif(not os.environ.get('DSNNML_MIGRATION_SOURCE_PYTHON'), reason='explicit source runtime required')
def test_owned_epoch_progress_preserves_source_across_runtimes(tmp_path):
    source = tmp_path / 'source'
    # POSIX venv executables are symlinks: resolving selects the base runtime
    # without its venv packages. Preserve the explicitly selected entry path.
    executable = Path(os.environ['DSNNML_MIGRATION_SOURCE_PYTHON']).absolute()
    assert executable.is_file()
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1')
    process = subprocess.run([str(executable), '-B', '-m', 'tests.training.runtime_resume_worker', str(source)],
                             env=env, capture_output=True, text=True, timeout=60)
    (tmp_path / 'producer.log').write_text(process.stdout + process.stderr, encoding='utf-8')
    assert process.returncode == 0, process.stdout + process.stderr
    before = hashes(source)
    source_report = json.loads((source / 'producer.json').read_text('utf-8'))
    model, trainer, store, train, val = setup(tmp_path / 'target')
    capture = Capture()
    expectation = os.environ.get('DSNNML_MIGRATION_EXPECT', 'restored')
    assert expectation in {'restored', 'reject-optimizer-schema'}
    if expectation == 'reject-optimizer-schema':
        # Pin the observed incompatibility; do not accept an arbitrary exception
        # as evidence of a correct rejection or normalize missing fields away.
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=3)
        target_group = optimizer.state_dict()['param_groups'][0]
        source_group = source_report['optimizer_group']
        assert set(target_group) ^ set(source_group) == {'decoupled_weight_decay'}
        newer_group = target_group if 'decoupled_weight_decay' in target_group else source_group
        assert newer_group['decoupled_weight_decay'] is True
        initial = {key: value.clone() for key, value in model.state_dict().items()}
        rng = torch.get_rng_state().clone()

        def forbidden_loss(*args):
            pytest.fail('incompatible explicit source entered training/evaluation')

        with pytest.raises(ValueError, match='^required resume rejected: checkpoint_state_invalid$'):
            trainer.fit(model, train, val, loss_fn=forbidden_loss, resume_store=store,
                        resume_source_root=source / 'progress', resume_source_job_id='source',
                        require_resume=True, exact_cpu_resume=True, event_logger=capture,
                        data_fingerprint=data_identity((train, val)))
        assert not capture.starts and not capture.epochs
        assert all(torch.equal(initial[key], value) for key, value in model.state_dict().items())
        assert torch.equal(rng, torch.get_rng_state())
        assert not store.manifest_path.exists()
        assert not (tmp_path / 'target/best/best.pt').exists()
        assert hashes(source) == before
        (tmp_path / 'outcome.json').write_text(json.dumps({
            'outcome': 'strictly_rejected_before_training', 'reason': 'changed_optimizer_schema',
            'source_python': source_report['python'], 'source_torch': source_report['torch'],
            'target_torch': str(torch.__version__), 'source_unchanged': True,
        }, indent=2), encoding='utf-8')
        return
    result = trainer.fit(model, train, val, resume_store=store, resume_source_root=source / 'progress',
                         resume_source_job_id='source', require_resume=True, exact_cpu_resume=True,
                         event_logger=capture, defer_checkpoint_cleanup=True,
                         data_fingerprint=data_identity((train, val)))
    assert result.resume_status == 'restored'
    assert result.resumed_from_epoch == 1 and result.resume_source_job_id == 'source'
    assert [r['epoch'] for r in capture.epochs] == [2, 3]
    assert result.history[:1] == source_report['history']
    assert hashes(source) == before
    payload, reason = store.load(store.root)
    assert payload is not None, reason
    assert payload['completed_epoch'] == 3
    assert all(moment['step'].item() == 6 for moment in payload['optimizer_state_dict']['state'].values())
    assert payload['scheduler_state_dict']['last_epoch'] == 3
    assert torch.isfinite(next(iter(payload['model_state_dict'].values()))).all()
